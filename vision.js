import {spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import {createInterface} from 'node:readline';
import {existsSync,mkdirSync,mkdtempSync,readdirSync,readFileSync,statSync,unlinkSync} from 'node:fs';
import {join,basename,relative,resolve} from 'node:path';

const root=import.meta.dir;
const localPython='D:/download/Miniconda3/envs/pytor/python.exe';
export const python=process.env.GREENWISE_PYTHON||(existsSync(localPython)?localPython:'python');
// A model directory is publishable only after train.py has finished finalize().
// best.pt is written during training; manifest.json is written last.
const requiredArtifacts=['best.pt','label_map.json','calibration.json','metrics.json','cases.json','case_library.npz'];
const defaultModel='artifacts/experiments/M2_v31_final';
const fallbackModels=['artifacts/vision_multi','artifacts/vision'];
const artifactPath=(dir,name)=>resolve(root,dir,name);
const manifestCache=new Map();
const cropZh={apple:'苹果',bean:'菜豆',corn:'玉米',cucumber:'黄瓜',grape:'葡萄',tomato:'番茄'};
function readJson(path){
  try{return JSON.parse(readFileSync(path,'utf8'))}catch{return null}
}
function dataCsvBasename(value){
  if(typeof value!=='string'||!value.trim())return '';
  return basename(value.trim().replaceAll('\\','/')).toLowerCase();
}
function visionFamily(dir,metrics=readJson(artifactPath(dir,'metrics.json'))){
  const csv=metrics?.config?.data_csv??metrics?.data_csv;
  if(dataCsvBasename(csv)==='field_split.csv')return 'field';
  return isMultiArtifactDir(dir)?'multi':'tomato';
}
function visionBackbone(dir,metrics=readJson(artifactPath(dir,'metrics.json'))){
  const configured=metrics?.config?.backbone??metrics?.backbone;
  if(typeof configured==='string'&&configured.trim())return configured.trim();
  const name=basename(resolve(root,dir)).toLowerCase();
  if(name.includes('efficientnet'))return 'efficientnet_b0';
  if(name.includes('resnet18'))return 'resnet18';
  if(name.includes('dino'))return 'dinov2';
  return 'resnet18';
}
function fileSha256(path){
  const hash=createHash('sha256');
  hash.update(readFileSync(path));
  return hash.digest('hex');
}
function isMultiArtifactDir(dir){
  if(basename(resolve(root,dir))==='vision_multi')return true;
  try{
    const data=JSON.parse(readFileSync(artifactPath(dir,'label_map.json'),'utf8'));
    return (data.classes||[]).some(item=>item&&typeof item.code==='string'&&item.code.includes('__'));
  }catch{return false}
}
function manifestConsistent(dir,requireOod=false){
  const multi=isMultiArtifactDir(dir);
  const manifest=artifactPath(dir,'manifest.json');
  if(!existsSync(manifest))return !multi&&!requireOod;
  try{
    const data=JSON.parse(readFileSync(manifest,'utf8'));
    if(data?.schema!==1||!data.files||typeof data.files!=='object'||Array.isArray(data.files))return false;
    const files=data.files;
    if(!Object.keys(files).length)return false;
    if(!requiredArtifacts.every(name=>Object.prototype.hasOwnProperty.call(files,name)))return false;
    if(requireOod&&(!Object.prototype.hasOwnProperty.call(files,'ood_reference.npz')||!existsSync(artifactPath(dir,'ood_reference.npz'))))return false;
    for(const [name,meta] of Object.entries(files)){
      if(typeof name!=='string'||!name||name==='.'||name==='..'||name.includes('/')||name.includes('\\'))return false;
      if(!meta||typeof meta!=='object'||!Number.isSafeInteger(meta.size)||meta.size<0)return false;
      if(typeof meta.sha256!=='string'||!/^[0-9a-f]{64}$/i.test(meta.sha256))return false;
      const path=artifactPath(dir,name);
      if(!existsSync(path))return false;
      const st=statSync(path);
      if(st.size!==meta.size)return false;
      const key=`${path}|${st.mtimeMs}|${st.size}`;
      if(!manifestCache.has(key))manifestCache.set(key,fileSha256(path));
      if(manifestCache.get(key)!==meta.sha256.toLowerCase())return false;
    }
    return true;
  }catch{return false}
}
const isDefaultDir=dir=>resolve(root,dir)===resolve(root,defaultModel);
export const visionComplete=(dir,{requireOod=false}={})=>requiredArtifacts.every(name=>existsSync(artifactPath(dir,name)))&&manifestConsistent(dir,requireOod);
export const visionDir=()=>{
  const env=(process.env.GREENWISE_VISION_DIR||'').trim();
  if(env)return env.replaceAll('\\','/');
  // A present default directory is authoritative even when damaged: never
  // silently downgrade to an older model after a failed publication.
  if(existsSync(resolve(root,defaultModel)))return defaultModel;
  for(const dir of fallbackModels)if(visionComplete(dir))return dir;
  return fallbackModels.at(-1);
};
export const visionScoped=(dir=visionDir())=>isDefaultDir(dir);
export const visionReady=()=>{
  const dir=visionDir();
  return visionComplete(dir,{requireOod:isDefaultDir(dir)});
};
export const visionCasesPath=()=>artifactPath(visionDir(),'cases.json');
function readFieldScope(){
  const data=readJson(join(root,'field-scope.json'));
  if(!Array.isArray(data))return null;
  const codes=data.filter(code=>typeof code==='string'&&code.trim()).map(code=>code.trim());
  return codes.length?[...new Set(codes)]:null;
}
function unavailable(dir,scoped,error){
  return {dir,complete:false,scoped,family:scoped?'field':visionFamily(dir),backbone:visionBackbone(dir),classes:0,labels:{},crops:[],error};
}
export function visionMeta(){
  const dir=visionDir();
  const scoped=isDefaultDir(dir);
  const metrics=readJson(artifactPath(dir,'metrics.json'));
  const family=scoped?'field':visionFamily(dir,metrics);
  const backbone=visionBackbone(dir,metrics);
  const scope=scoped?readFieldScope():null;
  const scopeError=scoped&&!scope?'field-scope.json 缺失或格式错误，范围限制模型不可用':null;
  try{
    const data=JSON.parse(readFileSync(artifactPath(dir,'label_map.json'),'utf8'));
    const allLabels={};
    for(const item of data.classes||[])if(item&&typeof item.code==='string')allLabels[item.code]=item.zh||item.code;
    const labels=scope?Object.fromEntries(scope.filter(code=>Object.hasOwn(allLabels,code)).map(code=>[code,allLabels[code]])):allLabels;
    const missingScope=scope?.some(code=>!Object.hasOwn(labels,code))?scope.filter(code=>!Object.hasOwn(labels,code)):[];
    const source=new Map();
    const classFile=family==='field'?'field_classes.json':'full_classes.json';
    for(const item of readJson(join(root,'data',classFile))?.classes||[]){
      if(!item||typeof item.code!=='string')continue;
      const crop=item.code.includes('__')?item.code.split('__')[0]:'tomato';
      source.set(item.code,{crop,zh:item.crop_zh||cropZh[crop]||crop});
    }
    const crops=new Map();
    for(const code of scope||Object.keys(labels)){
      const hit=source.get(code);
      if(hit){if(!crops.has(hit.crop))crops.set(hit.crop,hit.zh);continue}
      const crop=code.includes('__')?code.split('__')[0]:'tomato';
      if(!crops.has(crop))crops.set(crop,cropZh[crop]||crop);
    }
    const complete=!scopeError&&!missingScope.length&&visionComplete(dir,{requireOod:scoped});
    const error=scopeError||(missingScope.length?`范围限制缺少类别：${missingScope.join('、')}`:null)||(complete?undefined:`模型目录 ${dir} 产物不完整或校验失败，暂不可用`);
    const result={dir,complete,scoped,family,backbone,classes:Object.keys(labels).length,labels,crops:[...crops].map(([code,zh])=>({code,zh})).sort((a,b)=>a.code.localeCompare(b.code))};
    if(error)result.error=error;
    return result;
  }catch{
    return {...unavailable(dir,scoped,scopeError||`模型目录 ${dir} 标签映射缺失或损坏，暂不可用`),family,backbone};
  }
}
// Demo mode always uses a throwaway directory; it never reads or writes the
// formal service's images or saved records.
const demoMode=process.argv.includes('--demo');
let demoRoot=null;
if(demoMode){
  mkdirSync(join(root,'.cache'),{recursive:true});
  demoRoot=mkdtempSync(join(root,'.cache','greenwise-demo-'));
}
export const demoDirectory=()=>demoRoot;
// Normal and --evaluate services must never share a writable image directory:
// each cleanup task only knows the records in its own SQLite database.
// A custom GREENWISE_IMAGE_DIR is treated as a root; the mode subdirectory is
// always appended so sharing one configured root cannot merge the two services.
const imageMode=process.argv.includes('--evaluate')?'evaluate':'normal';
const configuredImageRoot=(process.env.GREENWISE_IMAGE_DIR||'').trim().replaceAll('\\','/').replace(/\/+$/,'');
const imageDir=demoMode
  ? join(demoRoot,'images')
  : configuredImageRoot
    ? `${configuredImageRoot}/${imageMode}`
    : (imageMode==='evaluate'?'eval-output/images':'artifacts/images');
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
  // The worker accepts only project-relative input, including for demo roots.
  const path=relative(root,join(imagesDirectory(),`${crypto.randomUUID()}.jpg`)).replaceAll('\\','/');
  await Bun.write(resolve(root,path),bytes);
  return {path,url:publicImage(path)};
}

// The Python worker owns one loaded network. Serialize requests so each JSON line
// belongs to exactly one job, even with simultaneous browser sessions.
let worker,queue=Promise.resolve();
const workerKey=dir=>`${resolve(root,dir)}|${isDefaultDir(dir)?'1':'0'}`;
function start(dir){
  const scoped=isDefaultDir(dir);
  const env={...process.env,GREENWISE_VISION_DIR:dir,GREENWISE_IMAGE_DIR:imageDir};
  if(scoped)env.GREENWISE_FIELD_SCOPE='1';else delete env.GREENWISE_FIELD_SCOPE;
  const child=spawn(python,['-B','-u','vision/worker.py'],{cwd:root,stdio:['pipe','pipe','inherit'],windowsHide:true,env});
  const lines=createInterface({input:child.stdout})[Symbol.asyncIterator]();
  const clear=()=>{if(worker?.child===child)worker=null};
  child.on('exit',clear);child.on('error',clear);child.stdin.on('error',clear);
  return {child,lines,dir,key:workerKey(dir)};
}
async function request(op,path,signal,extra={}){
  signal.throwIfAborted();
  const dir=visionDir();
  if(op!=='quality'&&!visionReady()){
    const meta=visionMeta();
    throw Error(meta.error||'尚无本地 CNN 权重，请先完成训练。');
  }
  const key=workerKey(dir);
  if(worker&&worker.key!==key){const old=worker;worker=null;old.child.kill();}
  const active=worker??=start(dir);
  const {child,lines}=active;
  const stop=()=>{if(worker?.child===child)worker=null;child.kill()};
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
