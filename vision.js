import {spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import {createInterface} from 'node:readline';
import {existsSync,mkdirSync,readdirSync,readFileSync,statSync,unlinkSync} from 'node:fs';
import {join,basename,resolve} from 'node:path';

const root=import.meta.dir;
const localPython='D:/download/Miniconda3/envs/pytor/python.exe';
export const python=process.env.GREENWISE_PYTHON||(existsSync(localPython)?localPython:'python');
// A model directory is publishable only after train.py has finished finalize().
// best.pt is written during training; metrics.json is written last.
const requiredArtifacts=['best.pt','label_map.json','calibration.json','metrics.json','cases.json','case_library.npz'];
const artifactPath=(dir,name)=>resolve(root,dir,name);
const manifestCache=new Map();
function fileSha256(path){
  const hash=createHash('sha256');
  hash.update(readFileSync(path));
  return hash.digest('hex');
}
function manifestConsistent(dir){
  const manifest=artifactPath(dir,'manifest.json');
  if(!existsSync(manifest))return dir!=='artifacts/vision_multi';
  try{
    const data=JSON.parse(readFileSync(manifest,'utf8'));
    if(data?.schema!==1||!data.files||typeof data.files!=='object')return false;
    for(const [name,meta] of Object.entries(data.files)){
      const path=artifactPath(dir,name);
      if(!existsSync(path)||!meta||typeof meta.sha256!=='string')return false;
      const st=statSync(path);
      if(st.size!==meta.size)return false;
      const key=`${path}|${st.mtimeMs}|${st.size}`;
      if(!manifestCache.has(key))manifestCache.set(key,fileSha256(path));
      if(manifestCache.get(key)!==meta.sha256)return false;
    }
    return true;
  }catch{return false}
}
export const visionComplete=dir=>requiredArtifacts.every(name=>existsSync(artifactPath(dir,name)))&&manifestConsistent(dir);
export const visionDir=()=>{
  const env=(process.env.GREENWISE_VISION_DIR||'').trim();
  if(env)return env.replaceAll('\\','/');
  return visionComplete('artifacts/vision_multi')?'artifacts/vision_multi':'artifacts/vision';
};
export const visionReady=()=>visionComplete(visionDir());
export const visionCasesPath=()=>artifactPath(visionDir(),'cases.json');
export function visionMeta(){
  const dir=visionDir();
  try{
    const data=JSON.parse(readFileSync(artifactPath(dir,'label_map.json'),'utf8'));
    const labels={};
    for(const item of data.classes||[])if(item&&typeof item.code==='string')labels[item.code]=item.zh||item.code;
    const crops=new Map();
    try{
      const full=JSON.parse(readFileSync(join(root,'data/full_classes.json'),'utf8'));
      for(const item of full.classes||[])if(item&&labels[item.code]){
        const code=item.code.includes('__')?item.code.split('__')[0]:'tomato';
        if(!crops.has(code))crops.set(code,item.crop_zh||item.crop||code);
      }
    }catch{}
    if(!crops.size){
      for(const code of Object.keys(labels)){
        const crop=code.includes('__')?code.split('__')[0]:'tomato';
        if(!crops.has(crop))crops.set(crop,crop==='tomato'?'番茄':crop);
      }
    }
    return {dir,complete:visionComplete(dir),classes:Object.keys(labels).length,labels,crops:[...crops].map(([code,zh])=>({code,zh})).sort((a,b)=>a.code.localeCompare(b.code))};
  }catch{return {dir,complete:false,classes:0,labels:{},crops:[]};}
}
// Normal and --evaluate services must never share a writable image directory:
// each cleanup task only knows the records in its own SQLite database.
const imageDir=(process.env.GREENWISE_IMAGE_DIR||(process.argv.includes('--evaluate')?'eval-output/images':'artifacts/images')).replaceAll('\\','/');
export const imagesDirectory=()=>resolve(root,imageDir);
export function cleanupOwnedImages(dir,keep=new Set(),now=Date.now(),maxAgeMs=7*86400000){
  mkdirSync(dir,{recursive:true});
  for(const name of readdirSync(dir)){
    if(keep.has(name))continue;
    const file=join(dir,name);
    try{if(now-statSync(file).mtimeMs>maxAgeMs)unlinkSync(file)}catch{}
  }
}
const valid=/^[\w-]+\.jpe?g$/i;
export function imageFile(name){return valid.test(name)?Bun.file(resolve(root,imageDir,name)):null}
function publicImage(path){
  const name=basename(path);
  if(!valid.test(name))throw Error('图片生成失败，请重试。');
  return '/images/'+name;
}
export async function upload(data){
  if(typeof data!=='string'||!/^data:image\/jpeg;base64,[\da-zA-Z+/]+=*$/.test(data)||data.length>950000)throw Error('请上传经过压缩的 JPEG 照片。');
  const bytes=Buffer.from(data.slice(data.indexOf(',')+1),'base64');
  if(bytes[0]!==255||bytes[1]!==216)throw Error('图片格式错误。');
  mkdirSync(imagesDirectory(),{recursive:true});
  const path=`${imageDir}/${crypto.randomUUID()}.jpg`;
  await Bun.write(resolve(root,path),bytes);
  return {path,url:publicImage(path)};
}

// The Python worker owns one loaded network. Serialize requests so each JSON line
// belongs to exactly one job, even with simultaneous browser sessions.
let worker,queue=Promise.resolve();
function start(){
  const dir=visionDir();
  const child=spawn(python,['-B','-u','vision/worker.py'],{cwd:root,stdio:['pipe','pipe','inherit'],windowsHide:true,env:{...process.env,GREENWISE_VISION_DIR:dir,GREENWISE_IMAGE_DIR:imageDir}});
  const lines=createInterface({input:child.stdout})[Symbol.asyncIterator]();
  const clear=()=>{if(worker?.child===child)worker=null};
  child.on('exit',clear);child.on('error',clear);child.stdin.on('error',clear);
  return {child,lines,dir};
}
async function request(op,path,signal,extra={}){
  signal.throwIfAborted();
  if(op!=='quality'&&!visionReady())throw Error('尚无本地 CNN 权重，请先完成训练。');
  if(worker&&worker.dir!==visionDir()){worker.child.kill();worker=null;}
  const {child,lines}=worker??=start();
  const stop=()=>{child.kill();worker=null};
  const deadline=AbortSignal.any([signal,AbortSignal.timeout(60000)]);
  deadline.addEventListener('abort',stop,{once:true});
  try{
    child.stdin.write(JSON.stringify({op,path,...extra})+'\n');
    const {value,done}=await lines.next();
    if(done)throw Error('视觉进程已退出，请检查 Python 环境和权重。');
    const info=JSON.parse(value);
    if(!info.ok)throw Error(typeof info.error==='string'&&info.error?info.error:'无法分析这张照片，请重新拍摄清晰叶片。');
    if(info.heatmap)info.heatmap=publicImage(info.heatmap);
    for(const item of info.matches||[])item.image=publicImage(item.image);
    return info;
  }finally{deadline.removeEventListener('abort',stop)}
}
export function vision(op,path,signal,extra={}){
  const job=queue.then(()=>request(op,path,signal,extra));
  queue=job.catch(()=>{});
  return job;
}
