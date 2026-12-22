import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {existsSync,mkdirSync} from 'node:fs';
import {join,basename} from 'node:path';

const root=import.meta.dir;
const localPython='D:/download/Miniconda3/envs/pytor/python.exe';
export const python=process.env.GREENWISE_PYTHON||(existsSync(localPython)?localPython:'python');
export const visionReady=()=>existsSync(join(root,'artifacts/vision/best.pt'));
const dir='artifacts/images';
const valid=/^[\w-]+\.jpe?g$/i;
export function imageFile(name){return valid.test(name)?Bun.file(join(root,dir,name)):null}
function publicImage(path){
  const name=basename(path);
  if(!valid.test(name))throw Error('图片生成失败，请重试。');
  return '/images/'+name;
}
export async function upload(data){
  if(typeof data!=='string'||!/^data:image\/jpeg;base64,[\da-zA-Z+/]+=*$/.test(data)||data.length>950000)throw Error('请上传经过压缩的 JPEG 照片。');
  const bytes=Buffer.from(data.slice(data.indexOf(',')+1),'base64');
  if(bytes[0]!==255||bytes[1]!==216)throw Error('图片格式错误。');
  mkdirSync(join(root,dir),{recursive:true});
  const path=`${dir}/${crypto.randomUUID()}.jpg`;
  await Bun.write(join(root,path),bytes);
  return {path,url:publicImage(path)};
}

// The Python worker owns one loaded network. Serialize requests so each JSON line
// belongs to exactly one job, even with simultaneous browser sessions.
let worker,queue=Promise.resolve();
function start(){
  const child=spawn(python,['-B','-u','vision/worker.py'],{cwd:root,stdio:['pipe','pipe','inherit'],windowsHide:true});
  const lines=createInterface({input:child.stdout})[Symbol.asyncIterator]();
  const clear=()=>{if(worker?.child===child)worker=null};
  child.on('exit',clear);child.on('error',clear);child.stdin.on('error',clear);
  return {child,lines};
}
async function request(op,path,signal){
  signal.throwIfAborted();
  if(op!=='quality'&&!visionReady())throw Error('尚无本地 CNN 权重，请先完成训练。');
  const {child,lines}=worker??=start();
  const stop=()=>{child.kill();worker=null};
  const deadline=AbortSignal.any([signal,AbortSignal.timeout(60000)]);
  deadline.addEventListener('abort',stop,{once:true});
  try{
    child.stdin.write(JSON.stringify({op,path})+'\n');
    const {value,done}=await lines.next();
    if(done)throw Error('视觉进程已退出，请检查 Python 环境和权重。');
    const info=JSON.parse(value);
    if(!info.ok)throw Error('无法分析这张照片，请重新拍摄清晰叶片。');
    if(info.heatmap)info.heatmap=publicImage(info.heatmap);
    for(const item of info.matches||[])item.image=publicImage(item.image);
    return info;
  }finally{deadline.removeEventListener('abort',stop)}
}
export function vision(op,path,signal){
  const job=queue.then(()=>request(op,path,signal));
  queue=job.catch(()=>{});
  return job;
}
