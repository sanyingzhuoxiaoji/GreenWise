import {mkdirSync} from 'node:fs';
import {ChatError} from './chat.js';
import {readKey,saveKey} from './keys.js';
import {openMemory} from './memory.js';
import {runAgent} from './agent.js';
import {imageFile,imagesDirectory,cleanupOwnedImages,visionReady,visionMeta,demoDirectory} from './vision.js';
import {calendar,journal,report,redact} from './exports.js';

process.chdir(import.meta.dir);
const testing=process.argv.includes('--evaluate');
const demo=process.argv.includes('--demo');
const historyEnabled=!testing;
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
    for(const name of store.history.imageNames()){
      const clean=typeof name==='string'?name.replace(/^\/images\//,''):'';
      if(clean)keep.add(clean);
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
  send(ws,'ready',{...(demo?{demo:true}:{}),historyEnabled,models:models.map((model,i)=>({
    provider:model.provider,id:model.id,thinking:model.thinking,vision:true,current:i===ws.data.index,
    thinkingLevel:ws.data.levels[i],configured:configured(model)
  }))});
}
function confirm(ws,signal,label,args,hooks){
  const id=crypto.randomUUID();
  return new Promise(resolve=>{
    const cancel=()=>answer(false);
    function answer(allow){
      signal.removeEventListener('abort',cancel);ws.data.pending=null;
      hooks?.answer?.(id,allow===true);resolve(allow);
    }
    signal.throwIfAborted();signal.addEventListener('abort',cancel,{once:true});
    ws.data.pending={id,answer};send(ws,'confirm',{id,label,args});
    hooks?.open?.(id,label,args);
  });
}
const redactDeep=value=>{
  if(typeof value==='string')return redact(value);
  if(Array.isArray(value))return value.map(redactDeep);
  if(value&&typeof value==='object'){
    const out={};
    for(const [key,item] of Object.entries(value))out[key]=redactDeep(item);
    return out;
  }
  return value;
};
function redactJsonText(text){
  if(typeof text!=='string')return redact(String(text??''));
  try{return JSON.stringify(redactDeep(JSON.parse(text)))}catch{return redact(text)}
}
function redactMemory(memory){
  if(!memory||typeof memory!=='object')return;
  if(typeof memory.summary==='string')memory.summary=redact(memory.summary);
  if(!Array.isArray(memory.turns))return;
  for(const turn of memory.turns){
    if(!Array.isArray(turn))continue;
    for(const message of turn){
      if(!message||typeof message!=='object')continue;
      if(typeof message.content==='string')message.content=message.role==='tool'?redactJsonText(message.content):redact(message.content);
      else if(message.content!==undefined)message.content=redactDeep(message.content);
      if(Array.isArray(message.tool_calls))for(const call of message.tool_calls){
        if(typeof call?.id==='string')call.id=redact(call.id);
        if(!call?.function)continue;
        if(typeof call.function.name==='string')call.function.name=redact(call.function.name);
        call.function.arguments=redactJsonText(call.function.arguments??'{}');
      }
      if(typeof message.tool_call_id==='string')message.tool_call_id=redact(message.tool_call_id);
      if(typeof message.name==='string')message.name=redact(message.name);
    }
  }
}
const activeConversations=new Set();
const plantExists=id=>store.list().some(plant=>plant.id===id);
const conversationIdOf=value=>{
  if(typeof value!=='string')return null;
  const id=value.trim();
  return id&&id.length<=100&&!/[\u0000-\u001f\u007f]/.test(id)?id:null;
};
function historyReply(ws,m){
  if(!historyEnabled)return send(ws,'error',{text:'当前模式不支持历史对话。'});
  const provider=models[ws.data.index].provider,requestId=m.requestId;
  const rawPlant=m.plantId===undefined?null:m.plantId;
  if(rawPlant!==null&&!Number.isSafeInteger(rawPlant))return send(ws,'error',{text:'历史对话参数不正确。'});
  const plantId=rawPlant,valid=plantId===null||plantExists(plantId);
  const conversations=valid?store.history.list(provider,plantId):[];
  const requested=conversationIdOf(m.conversationId);
  let conversationId=null,turns=[];
  if(valid&&requested){
    const data=store.history.get(provider,plantId,requested);
    if(data){conversationId=requested;turns=Array.isArray(data.turns)?data.turns:[]}
  }
  send(ws,'history',{requestId,plantId,provider,conversationId,conversations,turns});
}
function deleteHistoryReply(ws,m){
  if(!historyEnabled)return send(ws,'error',{text:'当前模式不支持历史对话。'});
  const provider=models[ws.data.index].provider,requestId=m.requestId;
  const rawPlant=m.plantId===undefined?null:m.plantId;
  if(rawPlant!==null&&!Number.isSafeInteger(rawPlant))return send(ws,'error',{text:'历史对话参数不正确。'});
  const plantId=rawPlant,id=conversationIdOf(m.conversationId),valid=plantId===null||plantExists(plantId);
  if(id&&valid){
    const key=`${provider}|${plantId}|${id}`;
    if(activeConversations.has(key))return send(ws,'error',{text:'该对话正在生成，请稍后重试。'});
    store.history.remove(provider,plantId,id);
  }
  const conversations=valid?store.history.list(provider,plantId):[];
  send(ws,'history',{requestId,plantId,provider,conversationId:null,conversations,turns:[]});
}
async function respond(ws,input,key,plantId){
  const state=ws.data,model=models[state.index];
  const group=demo?'full':testing&&['cnn','plain'].includes(input.group)?input.group:'full';
  const id=[model.provider,plantId,group].join(':');
  const persist=state.historyEnabled&&Object.hasOwn(input,'conversationId');
  const requestedId=persist?conversationIdOf(input.conversationId):null;
  const conversationKey=persist&&requestedId?`${model.provider}|${plantId}|${requestedId}`:null;
  if(conversationKey&&activeConversations.has(conversationKey))
    return send(ws,'error',{text:'该对话正在生成，请稍后重试。'});
  state.active=new AbortController();
  if(conversationKey)activeConversations.add(conversationKey);
  const signal=AbortSignal.any([state.active.signal,AbortSignal.timeout(180000)]);
  const start=performance.now();
  const crop=typeof input.crop==='string'?input.crop.trim().toLowerCase():'';
  const events=[],confirmEvents=new Map();
  const hooks=persist?{
    open(confirmId,label,args){
      const event={type:'confirm',id:redact(String(confirmId??'')),label:redact(String(label??'')),args:redactDeep(args??{}),allow:false};
      events.push(event);confirmEvents.set(confirmId,event);
    },
    answer(confirmId,allow){const event=confirmEvents.get(confirmId);if(event)event.allow=allow===true}
  }:undefined;
  const capture=(type,fields)=>{
    if(!persist)return;
    if(type==='text'){
      const chunk=String(fields.text??'');
      const last=events[events.length-1];
      if(last?.type==='text')last.text+=chunk;
      else events.push({type:'text',text:chunk});
    }else if(type==='plan')events.push({type:'plan',text:String(fields.text??'')});
    else if(type==='calling')events.push({type:'calling',id:redact(String(fields.id??'')),name:redact(String(fields.name??'')),label:redact(String(fields.label??'')),args:redactDeep(fields.args??{})});
    else if(type==='tool')events.push({type:'tool',id:redact(String(fields.id??'')),result:redactJsonText(fields.result),elapsed:fields.elapsed,isError:fields.isError===true});
  };
  let status='completed',error,ctx=null,conversationId=null,memory=null;
  try{
    if(persist){
      if(requestedId){
        const loaded=store.history.getMemory(model.provider,plantId,requestedId);
        if(!loaded){status='failed';error='对话不存在或已删除，请刷新页面后重新选择。'}
        else{memory=loaded;conversationId=requestedId}
      }else memory={turns:[],summary:''};
    }else{
      if(!state.histories.has(id))state.histories.set(id,{turns:[],summary:''});
      memory=state.histories.get(id);
    }
    if(!error){
      ctx={store,model,plantId,key,group,signal,session:state.session,task:crypto.randomUUID(),
        crop,level:state.levels[state.index],memory,journal:audit,retries:0,keepPhoto:persist,
        send:(type,fields)=>{send(ws,type,fields);capture(type,fields)},library:()=>library(ws),
        confirm:(label,args)=>confirm(ws,signal,label,args,hooks)};
      try{
        await runAgent(ctx,input);signal.throwIfAborted();
      }catch(e){
        if(state.active.signal.aborted)status='aborted';
        else{
          status='failed';error=signal.aborted?'请求超时，请重试。':e instanceof ChatError?e.message:'无法处理请求，请检查网络、图片或档案后重试。';
          console.error('处理失败',ctx.task,e.name,e.stack?.split('\n')[1]?.trim());
        }
      }
      if(persist){
        try{
          for(const event of events)if(event.type==='text'||event.type==='plan')event.text=redact(event.text);
          redactMemory(ctx.memory);
          const turn={
            text:ctx.text,
            photo:ctx.photo?.url&&/^\/images\/[\w-]+\.jpe?g$/i.test(ctx.photo.url)?ctx.photo.url:null,
            crop,events,elapsed:Math.round(performance.now()-start),status
          };
          const saved=store.history.append(model.provider,plantId,conversationId,turn,ctx.memory);
          if(!saved)throw new Error('历史保存未返回会话编号');
          conversationId=saved;
          const conversations=store.history.list(model.provider,plantId);
          send(ws,'historySaved',{plantId,provider:model.provider,conversationId:saved,conversations});
        }catch(e){
          status='failed';error='未能保存本轮对话，请检查本地存储后重试。';
          console.error('历史保存失败',ctx.task,e.name);
        }
      }
    }
  }catch(e){
    if(!error){
      if(state.active.signal.aborted)status='aborted';
      else{
        status='failed';error=e instanceof ChatError?e.message:'无法处理请求，请检查网络、图片或档案后重试。';
        console.error('处理失败',state.session,e.name,e.stack?.split('\n')[1]?.trim());
      }
    }
  }finally{
    if(conversationKey)activeConversations.delete(conversationKey);
    state.active=null;
    const logCtx=ctx||{session:state.session,task:crypto.randomUUID(),model,level:state.levels[state.index],text:String(input.text??''),retries:0};
    audit.log(logCtx,'turn',{group,plantId},error||status,status==='completed',performance.now()-start,ctx?.retries??0);
    if(error)send(ws,'error',{text:error});else send(ws,'done',{status});
  }
}
function receive(ws,raw){
  const s=ws.data,m=JSON.parse(raw);
  if(m.type==='history'){historyReply(ws,m);return}
  if(m.type==='deleteHistory'){deleteHistoryReply(ws,m);return}
  if(s.active){
    if(m.stop)s.active.abort();
    if(m.type==='confirm'&&s.pending&&m.id===s.pending.id)s.pending.answer(m.allow===true);
    else if(typeof m.text==='string'&&!m.stop)send(ws,'error',{text:'该对话正在生成，请稍后重试。'});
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
  if(historyEnabled&&Object.hasOwn(m,'conversationId')&&m.conversationId!==null&&m.conversationId!==''&&!conversationIdOf(m.conversationId))
    return send(ws,'error',{text:'对话参数不正确，请刷新页面后重试。'});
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
    index:defaultModelIndex,levels:models.map(()=>'auto'),histories:new Map(),session:crypto.randomUUID(),historyEnabled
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
