import {ChatError,complete} from './chat.js';
import {readKey,saveKey} from './keys.js';
import {weather} from './weather.js';
const host='127.0.0.1:7381';
const notes={
  '绿萝':'喜明亮散射光。表层约 2 厘米变干再浇透，倒掉积水。黄叶伴盆土长期潮湿时先检查排水和根系。',
  '番茄':'结果期保持水分相对稳定，优先在早晨从根部浇水，保持通风。叶片出现斑点时记录扩展范围，避免打湿叶面。',
  '多肉':'优先保证排水和充足光照，逐渐适应强光。盆土干透后再考虑浇水，休眠期减少浇水。',
  '龟背竹':'明亮散射光，表层数厘米干后浇透，避免积水。新叶未展开时不要用手强行剥开。'
};
const tools=[
  {name:'weather_lookup',label:'天气预报查询',description:'查询城市或区的实时天气、逐小时和逐日预报。没有地点时默认上海杨浦区。',parameters:{type:'object',properties:{city:{type:'string',description:'城市或区名，例如杨浦区、杭州'}},additionalProperties:false}},
  {name:'care_lookup',label:'养护手册查询',description:'查询本地养护笔记，仅支持绿萝、番茄、多肉、龟背竹。',parameters:{type:'object',properties:{plant:{type:'string',enum:Object.keys(notes)}},required:['plant'],additionalProperties:false}},
  {name:'review_date',label:'计算复查日期',description:'按上海时间计算从今天起 N 天后的日期，不会设置提醒。',parameters:{type:'object',properties:{days:{type:'integer',minimum:1,maximum:90}},required:['days'],additionalProperties:false}}
];
const system='你是 GreenWise 中文植物养护助手。使用简短自然的纯文本，不用 Markdown。涉及绿萝、番茄、多肉、龟背竹的养护问题先调用 care_lookup。询问几天后复查时调用 review_date，不能声称已设提醒。只提供养护参考，不做病害确诊。图片仅供你观察，未接入 CNN。不得声称使用其他工具或访问本机。';
const weatherPrompt='涉及天气、降雨、室外温湿度或根据预报安排养护时，调用 weather_lookup，优先使用用户指定的地点，未指定时用杨浦区。说明查询地点。查询失败或缺失数据时明确说明，不推测天气。';
async function runTool(name,a,signal){
  if(name==='weather_lookup')return JSON.stringify(await weather(a.city,signal));
  if(name==='care_lookup' && Object.hasOwn(notes,a.plant))return notes[a.plant];
  if(name==='review_date' && Number.isInteger(a.days) && a.days>=1 && a.days<=90){
    const format=new Intl.DateTimeFormat('sv-SE',{timeZone:'Asia/Shanghai'});
    return `今天 ${format.format(Date.now())}，${a.days} 天后 ${format.format(Date.now()+a.days*86400000)}`;
  }
  throw Error('不支持的工具或参数');
}
const models=[
  {provider:'tongji',id:'DeepSeek-V4.1-Flash',url:'https://agi.tongji.edu.cn/v1/chat/completions',thinking:['auto','off','low','high','max'],vision:true},
  {provider:'zhipu-coding',id:'glm-5.4',url:'https://open.bigmodel.cn/api/coding/paas/v4/chat/completions',thinking:['auto','low','high','max'],vision:true}
];
const definitions=tools.map(({name,description,parameters})=>({type:'function',function:{name,description,parameters}}));
const send=(ws,type,fields={})=>ws.send(JSON.stringify({type,...fields}));

function settings(ws){
  send(ws,'ready',{models:models.map(({provider,id,thinking,vision},i)=>({
    provider,id,thinking,vision,current:i===ws.data.index,
    thinkingLevel:ws.data.levels[i],configured:!!readKey(provider)
  }))});
}

async function execute(ws,call,signal){
  const {name,arguments:raw}=call.function;
  const tool=tools.find(t=>t.name===name);
  let args;
  try{args=JSON.parse(raw||'{}')}catch{args=null}
  const start=performance.now();
  send(ws,'calling',{id:call.id,label:tool?.label||'未知工具',args});
  let result,isError=false;
  try{
    if(!tool||!args||typeof args!=='object'||Array.isArray(args)||
       Object.keys(args).some(k=>!Object.hasOwn(tool.parameters.properties,k))||
       (name==='care_lookup'&&typeof args.plant!=='string'))throw Error('工具参数不正确');
    result=await runTool(name,args,signal);
  }catch(e){
    isError=true;
    result=name==='weather_lookup'?e.message:'工具名称或参数不正确';
  }
  signal.throwIfAborted();
  send(ws,'tool',{id:call.id,result,elapsed:performance.now()-start,isError});
  return {role:'tool',tool_call_id:call.id,content:isError?`调用失败：${result}`:result};
}

async function respond(ws,{text,image},key){
  const state=ws.data;
  const model=models[state.index];
  const history=state.histories[state.index];
  const content=image?[{type:'text',text},{type:'image_url',image_url:{url:image}}]:text;
  const messages=[{role:'system',content:system+weatherPrompt},...history.flat(),{role:'user',content}];
  const first=messages.length-1;
  state.active=new AbortController();
  const signal=AbortSignal.any([state.active.signal,AbortSignal.timeout(180000)]);
  try{
    for(let round=0;round<6;round++){
      const reply=await complete(model,key,state.levels[state.index],messages,definitions,signal,
        text=>send(ws,'text',{text}));
      signal.throwIfAborted();
      messages.push(reply);
      if(!reply.tool_calls){
        history.push(messages.slice(first));
        if(history.length>10)history.shift();
        send(ws,'done',{status:'completed'});
        return;
      }
      if(reply.tool_calls.length>8)break;
      for(const call of reply.tool_calls)messages.push(await execute(ws,call,signal));
    }
    throw new ChatError('工具调用次数过多，请拆分问题再试。');
  }catch(e){
    if(state.active.signal.aborted)send(ws,'done',{status:'aborted'});
    else send(ws,'error',{text:signal.aborted?'请求超时，请重试。':e instanceof ChatError?e.message:'无法读取模型响应，请检查网络后重试。'});
  }finally{state.active=null}
}

function receive(ws,raw){
  const s=ws.data;
  const m=JSON.parse(raw);
  if(s.active){if(m.stop)s.active.abort();return}
  const model=models[s.index];
  if(m.type==='key'){
    if(m.provider!==model.provider)throw Error();
    saveKey(model.provider,m.key);
    s.histories[s.index]=[];
    settings(ws);
    return;
  }
  if(m.type==='change'){
    if(Number.isInteger(m.index)&&models[m.index]){
      if(m.level===undefined)s.index=m.index;
      else if(m.index===s.index&&model.thinking.includes(m.level))s.levels[s.index]=m.level;
    }
    settings(ws);return;
  }
  if(typeof m.text!=='string'||!m.text.trim()||m.text.length>2000)
    return send(ws,'error',{text:'请输入 1 至 2000 字的养护问题。'});
  if(m.image&&(!model.vision||typeof m.image!=='string'||!/^data:image\/jpeg;base64,[a-zA-Z0-9+/]+=*$/.test(m.image)))
    return send(ws,'error',{text:'当前模型或图片格式不支持照片，请切换模型或移除照片。'});
  const key=readKey(model.provider);
  if(!key)return send(ws,'error',{text:'请先设置当前模型的 API Key。'});
  void respond(ws,m,key);
}

Bun.serve({hostname:'127.0.0.1',port:7381,idleTimeout:120,fetch(req,server){
  if(req.headers.get('host')!==host)return new Response(null,{status:403});
  const path=new URL(req.url).pathname;
  if(path==='/chat'&&req.headers.get('origin')===`http://${host}`&&server.upgrade(req,{data:{
    index:0,levels:models.map(()=>'auto'),histories:models.map(()=>[])
  }}))return;
  if(path==='/')return new Response(Bun.file(import.meta.dir+'/index.html'),{headers:{'X-Frame-Options':'DENY','Cache-Control':'no-store'}});
  return new Response(null,{status:404});
},websocket:{
  idleTimeout:0,maxPayloadLength:1000000,
  open(ws){try{settings(ws)}catch{ws.close(1011)}},
  close(ws){ws.data.active?.abort()},
  message(ws,raw){
    try{receive(ws,raw)}
    catch{send(ws,'error',{text:'请求未处理，请检查输入和 .local 目录权限。'})}
  }
}});
console.log('GreenWise http://'+host);
