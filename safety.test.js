import {test,expect} from 'bun:test';
import {mkdirSync,writeFileSync,utimesSync,existsSync,rmSync} from 'node:fs';
import {join} from 'node:path';
import {redact,calendar} from './exports.js';
import {readCompletion} from './chat.js';
import {imageFile,cleanupOwnedImages} from './vision.js';

test('记录只保留问题，不保存身份信息、照片编码和密钥',()=>{
  const s=redact('杨浦区浇水 13812345678 110101200001010001 user@example.org API Key: sk-test123 data:image/jpeg;base64,abcd');
  expect(s).toContain('杨浦区浇水');
  expect(s).not.toMatch(/13812345678|110101200001010001|user@|test123|abcd/);
});
test('图片请求不能访问任意本机目录或密钥',()=>{
  for(const path of ['../.local/tongji.key','..\\key.jpg','%2fetc.jpg','example.png'])expect(imageFile(path)).toBeNull();
});
test('评估服务清理只删除自己目录中的过期临时图片',()=>{
  const root='.cache/cleanup-isolation-test';
  const normal=join(root,'normal');
  const evalDir=join(root,'eval');
  rmSync(root,{recursive:true,force:true});
  try{
    mkdirSync(normal,{recursive:true});
    mkdirSync(evalDir,{recursive:true});
    const old=new Date(Date.now()-8*86400000);
    writeFileSync(join(normal,'saved.jpg'),'normal-saved');
    writeFileSync(join(evalDir,'temp.jpg'),'eval-temp');
    utimesSync(join(normal,'saved.jpg'),old,old);
    utimesSync(join(evalDir,'temp.jpg'),old,old);
    cleanupOwnedImages(evalDir,new Set());
    expect(existsSync(join(normal,'saved.jpg'))).toBe(true);
    expect(existsSync(join(evalDir,'temp.jpg'))).toBe(false);
  }finally{
    rmSync(root,{recursive:true,force:true});
  }
});
test('并行工具流的参数分片不能串入其他调用，截断响应不能当成已完成',async()=>{
  const frames=[
    {delta:{tool_calls:[{index:0,id:'a',function:{name:'weather_lookup',arguments:'{"city":"杨'}},{index:1,id:'b',function:{name:'knowledge_search',arguments:'{"query":"浇水"}'}}]}},
    {delta:{tool_calls:[{index:0,function:{arguments:'浦区"}'}}]},finish_reason:'tool_calls'}
  ];
  const body=parts=>new Response(parts.map(f=>`data: ${JSON.stringify({choices:[f]})}\n\n`).join('')).body;
  const reply=await readCompletion(body(frames),()=>{});
  expect(reply.tool_calls.map(x=>JSON.parse(x.function.arguments))).toEqual([{city:'杨浦区'},{query:'浇水'}]);
  await expect(readCompletion(body(frames.slice(0,1)),()=>{})).rejects.toThrow('未完整');
});
test('日历只包含待复查的整日任务并转义换行',async()=>{
  const out=await calendar({plant:{id:1,name:'番茄'},plans:[{id:1,title:'观察\n复查',dueDate:'2027-02-03'},{id:2,title:'旧任务',done:true,dueDate:'2027-01-01'}]}).text();
  expect(out).toContain('VALUE=DATE:20270203');expect(out).not.toContain('旧任务');expect(out).toContain('观察 复查');
});
