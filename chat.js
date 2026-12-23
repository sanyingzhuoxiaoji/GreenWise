import {createInterface} from 'node:readline';
import {Readable} from 'node:stream';

export class ChatError extends Error {}

// OpenAI-compatible SSE: a tool name and JSON arguments can span several events.
export async function readCompletion(body, emit) {
  const message={role:'assistant',content:''};
  const calls=new Map();
  let finish;
  const lines=createInterface({input:Readable.fromWeb(body),crlfDelay:Infinity});
  for await (const line of lines) {
    if(!line.startsWith('data:'))continue;
    const payload=line.slice(5).trim();
    if(payload==='[DONE]')break;
    if(!payload)continue;
    const frame=JSON.parse(payload);
    if(frame.error)throw new ChatError('模型服务中断，请稍后重试。');
    const choice=frame.choices?.[0];
    if(!choice)continue;
    const delta=choice.delta||{};
    if(delta.content){message.content+=delta.content;emit(delta.content)}
    // Kept only in the local conversation for provider-required tool round trips.
    if(delta.reasoning_content)message.reasoning_content=(message.reasoning_content||'')+delta.reasoning_content;
    for(const part of delta.tool_calls||[]){
      const index=part.index??0;
      let call=calls.get(index);
      if(!call){
        call={type:'function',id:'',function:{name:'',arguments:''}};
        calls.set(index,call);
      }
      if(part.id)call.id=part.id;
      call.function.name+=part.function?.name||'';
      call.function.arguments+=part.function?.arguments||'';
    }
    if(choice.finish_reason)finish=choice.finish_reason;
  }
  if(!['tool_calls','stop'].includes(finish))throw new ChatError('回复未完整返回，请缩短问题或重试。');
  if(calls.size){
    message.tool_calls=[...calls.values()];
    if(message.tool_calls.some(c=>!c.id||!c.function.name))throw new ChatError('模型返回的工具请求不完整。');
  }else if(!message.content.trim())throw new ChatError('模型没有返回正文，请重试。');
  return message;
}

export async function complete(model,key,level,messages,tools,signal,emit){
  const options=level==='auto'?{}:{thinking:{type:level==='off'?'disabled':'enabled'}};
  if(model.provider==='zhipu-coding')options.tool_stream=true;
  if(!['auto','off'].includes(level))options.reasoning_effort=level;
  let response;
  try{
    response=await fetch(model.url,{
      method:'POST',redirect:'error',signal,
      headers:{'Content-Type':'application/json',Authorization:`Bearer ${key}`},
      body:JSON.stringify({model:model.id,messages,tools:tools.length?tools:undefined,stream:true,...options})
    });
  }catch(error){
    if(signal?.aborted)throw error;
    throw new ChatError(model.provider==='omp'
      ? '无法连接本机 OMP 网关，请先启动 omp auth-broker 与 omp auth-gateway。'
      : '无法连接模型服务，请检查网络后重试。');
  }
  if(!response.ok){
    await response.body?.cancel();
    const reason={400:'请检查图片、思考档位或上下文长度',401:'请重新填写 API Key',403:'请检查密钥权限和接口类型',429:'额度不足或请求过快，请稍后重试'};
    const error=new ChatError(`模型请求失败（${response.status}），${reason[response.status]||'请检查所选服务或稍后重试'}。`);
    error.retryable=response.status===429||response.status>=500;
    throw error;
  }
  return readCompletion(response.body,emit);
}
