import {mkdirSync} from 'node:fs';
import {ChatError} from './chat.js';
import {readKey,saveKey} from './keys.js';
import {openMemory} from './memory.js';
import {runAgent} from './agent.js';
import {imageFile,imagesDirectory,cleanupOwnedImages,visionReady,visionMeta,demoDirectory} from './vision.js';
import {calendar,journal,report} from './exports.js';

process.chdir(import.meta.dir);
const testing=process.argv.includes('--evaluate');
const demo=process.argv.includes('--demo');
const port=demo?7383:testing?7382:7381,host=`127.0.0.1:${port}`;
// --demo uses a throwaway folder under .cache: records, logs and images never
// touch .local or the formal service's files.
const folder=demo?demoDirectory():(testing?'eval-output':'.local');
mkdirSync(folder,{recursive:true});
const store=openMemory(`${folder}/plants.sqlite`);
const audit=journal(`${folder}/events.sqlite`);
function cleanupImages(){
  try{
    const dir=imagesDirectory();
    mkdirSync(dir,{recursive:true});
    const keep=new Set();
    for(const plant of store.list()){
      for(const visit of store.report(plant.id).visits||[]){
        for(const url of [visit.photo,visit.heatmap]){
          const m=typeof url==='string'?url.match(/^\/images\/([\w-]+\.jpe?g)$/i):null;
          if(m)keep.add(m[1]);
        }
      }
    }
    cleanupOwnedImages(dir,keep);
  }catch{}
}
cleanupImages();
setInterval(cleanupImages,6*3600000);
// Each mode has its own image directory and database, so neither cleanup can
// delete the other service's saved photos or heatmaps.
const ompGatewayUrl=(demo?'http://127.0.0.1:4000/v1/chat/completions':(process.env.OMP_GATEWAY_URL||'http://127.0.0.1:4000/v1/chat/completions')).trim().replace(/\/+$/,'');
const ompGatewayBase=ompGatewayUrl.replace(/\/v1\/chat\/completions$/,'');
const ompRoles=['@smol','@tiny','@slow','@task','@commit','@default','@plan','@vision'];
async function ompModelIds(){
  const ids=[];
  if(demo){
    // Demo only exposes @smol and the local gateway's public chat models.
    ids.push('@smol');
  }else{
    const envModel=(process.env.OMP_MODEL||'').trim();
    if(envModel)ids.push(envModel);
    ids.push(...ompRoles);
  }
  try{
    const response=await fetch(`${ompGatewayBase}/v1/models`,{signal:AbortSignal.timeout(2500)});
    if(response.ok){
      const data=await response.json();
      for(const model of data.data||[]){
        if(model?.id&&!/image/i.test(model.id))ids.push(model.id);
      }
    }
  }catch{}
  return [...new Set(ids)];
}
const ompModels=(await ompModelIds()).map(id=>({provider:'omp',id,url:ompGatewayUrl,thinking:['auto','off','low','high','max'],local:true}));
const models=demo?ompModels:[
  {provider:'tongji',id:'DeepSeek-V4.1-Flash',url:'https://agi.tongji.edu.cn/v1/chat/completions',thinking:['auto','off','low','high','max']},
  {provider:'zhipu-coding',id:'glm-5.4',url:'https://open.bigmodel.cn/api/coding/paas/v4/chat/completions',thinking:['auto','low','high','max']},
  // Local omp auth-gateway: expose every gateway chat model and omp role.
  // @smol stays the documented non-GPT default; GPT entries are selectable when the user wants them.
  ...ompModels
];
const defaultModelIndex=demo?Math.max(0,models.findIndex(model=>model.provider==='omp'&&model.id==='@smol')):0;
const configured=model=>model.provider==='omp'||(!demo&&!!readKey(model.provider));
const send=(ws,type,fields={})=>{if(ws.readyState===1)ws.send(JSON.stringify({type,...fields}))};
function library(ws){send(ws,'library',{plants:store.list(),due:store.due(),vision:visionReady(),visionInfo:visionMeta()})}
function settings(ws){
  send(ws,'ready',{...(demo?{demo:true}:{}),models:models.map((model,i)=>({
    provider:model.provider,id:model.id,thinking:model.thinking,vision:true,current:i===ws.data.index,
    thinkingLevel:ws.data.levels[i],configured:configured(model)
  }))});
}
function confirm(ws,signal,label,args){
  const id=crypto.randomUUID();
  return new Promise(resolve=>{
    const cancel=()=>answer(false);
    function answer(allow){
      signal.removeEventListener('abort',cancel);ws.data.pending=null;resolve(allow);
    }
    signal.throwIfAborted();signal.addEventListener('abort',cancel,{once:true});
    ws.data.pending={id,answer};send(ws,'confirm',{id,label,args});
  });
}
async function respond(ws,input,key,plantId){
  const state=ws.data,model=models[state.index];
  const group=demo?'full':testing&&['cnn','plain'].includes(input.group)?input.group:'full';
  const id=[model.provider,plantId,group].join(':');
  if(!state.histories.has(id))state.histories.set(id,{turns:[],summary:''});
  state.active=new AbortController();
  const signal=AbortSignal.any([state.active.signal,AbortSignal.timeout(180000)]);
  const start=performance.now();
  const crop=typeof input.crop==='string'?input.crop.trim().toLowerCase():'';
  const ctx={store,model,plantId,key,group,signal,session:state.session,task:crypto.randomUUID(),
    crop,level:state.levels[state.index],memory:state.histories.get(id),journal:audit,retries:0,
    send:(type,fields)=>send(ws,type,fields),library:()=>library(ws),confirm:(label,args)=>confirm(ws,signal,label,args)};
  let status='completed',error;
  try{
    await runAgent(ctx,input);signal.throwIfAborted();
  }catch(e){
    if(state.active.signal.aborted)status='aborted';
    else{
      status='failed';error=signal.aborted?'请求超时，请重试。':e instanceof ChatError?e.message:'无法处理请求，请检查网络、图片或档案后重试。';
      console.error('处理失败',ctx.task,e.name,e.stack?.split('\n')[1]?.trim());
    }
  }finally{
    state.active=null;
    audit.log(ctx,'turn',{group,plantId},error||status,status==='completed',performance.now()-start,ctx.retries);
    if(error)send(ws,'error',{text:error});else send(ws,'done',{status});
  }
}
function receive(ws,raw){
  const s=ws.data,m=JSON.parse(raw);
  if(s.active){
    if(m.stop)s.active.abort();
    if(m.type==='confirm'&&s.pending&&m.id===s.pending.id)s.pending.answer(m.allow===true);
    return;
  }
  const model=models[s.index];
  if(m.type==='key'){
    if(demo)return send(ws,'error',{text:'体验模式无需设置密钥。'});
    if(testing||m.provider!==model.provider)throw Error();
    saveKey(model.provider,m.key);
    for(const id of s.histories.keys())if(id.startsWith(model.provider+':'))s.histories.delete(id);
    settings(ws);return;
  }
  if(m.type==='change'){
    if(Number.isInteger(m.index)&&models[m.index]){
      if(m.level===undefined)s.index=m.index;
      else if(m.index===s.index&&model.thinking.includes(m.level))s.levels[s.index]=m.level;
    }
    settings(ws);return;
  }
  if(m.type==='library'){library(ws);return}
  if(typeof m.text!=='string'||!m.text.trim()||m.text.length>2000)
    return send(ws,'error',{text:'请输入 1 至 2000 字的养护问题。'});
  if(m.image&&(typeof m.image!=='string'||m.image.length>950000||!/^data:image\/jpeg;base64,[a-zA-Z0-9+/]+=*$/.test(m.image)))
    return send(ws,'error',{text:'图片格式不正确，请重新上传。'});
  if(m.crop!==undefined&&(typeof m.crop!=='string'||m.crop.length>30||(m.crop.trim()&&!/^[a-z][a-z0-9_]*$/.test(m.crop.trim().toLowerCase()))))
    return send(ws,'error',{text:'作物参数不正确，请重新选择。'});
  const crop=typeof m.crop==='string'?m.crop.trim().toLowerCase():'';
  if(crop){
    const meta=visionMeta();
    if(!meta.complete||!meta.crops.some(item=>item.code===crop))
      return send(ws,'error',{text:'作物参数不正确，请重新选择。'});
  }
  const plantId=m.plantId??null;
  if(plantId!==null&&(!Number.isSafeInteger(plantId)||!store.list().some(x=>x.id===plantId)))
    return send(ws,'error',{text:'档案不存在，请重新选择。'});
  const key=demo
    ? 'local'
    : model.provider==='omp'
      ? (readKey(model.provider)||process.env.OMP_GATEWAY_TOKEN||'local')
      : readKey(model.provider);
  if(!key)return send(ws,'error',{text:'请先设置当前模型的 API Key。'});
  void respond(ws,m,key,plantId);
}
const headers={'X-Frame-Options':'DENY','Cache-Control':'no-store','X-Content-Type-Options':'nosniff','Cross-Origin-Resource-Policy':'same-origin'};
Bun.serve({hostname:'127.0.0.1',port,idleTimeout:120,fetch(req,server){
  if(req.headers.get('host')!==host)return new Response(null,{status:403});
  const path=new URL(req.url).pathname;
  if(path==='/chat'&&req.headers.get('origin')===`http://${host}`&&server.upgrade(req,{data:{
    index:defaultModelIndex,levels:models.map(()=>'auto'),histories:new Map(),session:crypto.randomUUID()
  }}))return;
  if(path==='/'||['/app.js','/app.css'].includes(path))return new Response(Bun.file(path==='/'?'index.html':path.slice(1)),{headers});
  if(path==='/logs')return audit.view();
  const match=path.match(/^\/(report|calendar)\/(\d+)$/);
  if(match&&store.list().some(p=>p.id===Number(match[2]))){
    const info=store.report(Number(match[2]));return match[1]==='report'?report(info):calendar(info);
  }
  if(path.startsWith('/images/')){const file=imageFile(path.slice(8));if(file&&file.size>0)return new Response(file,{headers})}
  return new Response(null,{status:404});
},websocket:{
  idleTimeout:0,maxPayloadLength:1000000,
  open(ws){try{settings(ws);library(ws)}catch{ws.close(1011)}},
  close(ws){ws.data.active?.abort()},
  message(ws,raw){try{receive(ws,raw)}catch{send(ws,'error',{text:'请求未处理，请检查输入和本地目录权限。'})}}
}});
console.log('GreenWise http://'+host);
