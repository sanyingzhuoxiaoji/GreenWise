import {Database} from 'bun:sqlite';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';

export function redact(value){
  return String(value).replace(/data:image\/[^;]+;base64,[\w+/=]+/gi,'[图片]')
    .replace(/(?:bearer\s+|sk-|(?:api[_ -]?key|密钥)\s*[:：=]?\s*)[\w.\-+\/=]+/gi,'[密钥]')
    .replace(/\b(?:1[3-9]\d{9}|\d{17}[\dXx])\b/g,'[号码]')
    .replace(/[\w.+-]+@[\w.-]+\.[a-z]+/gi,'[邮箱]');
}
const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function page(title,body){
  return new Response(`<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${esc(title)}</title><style>body{font:16px/1.7 system-ui;color:#203c30;margin:4vw auto;width:min(94%,1080px)}h1{font-size:26px}h2{font-size:19px}table{width:100%;border-collapse:collapse;font-size:14px}td,th{border:1px solid #ccd8cd;text-align:left;padding:7px;overflow-wrap:anywhere}th{background:#eff4ed}button{float:right;padding:8px 14px;cursor:pointer}img{width:min(42%,240px);vertical-align:middle;margin:5px}section{border-bottom:1px solid #ccd8cd;padding:12px 0;break-inside:avoid}small{color:#526956}@media print{button{display:none}}</style><button onclick="window.print()">打印 / 存为 PDF</button><h1>${esc(title)}</h1>${body}</html>`,{headers:{'Content-Type':'text/html;charset=utf-8','Cache-Control':'no-store','X-Frame-Options':'DENY'}});
}
export function journal(filename){
  const db=new Database(filename,{create:true});
  db.run(`CREATE TABLE IF NOT EXISTS events(time TEXT,session TEXT,task TEXT,model TEXT,effort TEXT,input TEXT,tool TEXT,args TEXT,summary TEXT,success INTEGER,ms INTEGER,retries INTEGER)`);
  const save=db.prepare('INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?,?)');
  return {
    log(ctx,name,args,summary,ok,ms,retries){
      save.run(new Date().toISOString(),ctx.session,ctx.task,ctx.model.id,ctx.level,redact(ctx.text),name,redact(JSON.stringify(args)).slice(0,500),redact(summary).slice(0,300),Number(ok),Math.round(ms),retries);
    },
    view(){
      const rows=db.query('SELECT * FROM events ORDER BY rowid DESC LIMIT 200').all();
      return page('GreenWise · 最近 200 条调用记录',`<p>时间按北京时间显示。任务编号相同的记录属于一次提问，turn 为端到端计时。</p><table><tr>${['时间 / 任务','模型与档位','问题','工具与参数','返回摘要','结果','耗时 / 重试'].map(x=>`<th>${x}</th>`).join('')}</tr>${rows.map(r=>`<tr>${[new Date(r.time).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai'})+' '+r.task.slice(0,8),r.model+' / '+r.effort,r.input,r.tool+' '+r.args,r.summary,r.success?'成功':'失败',r.ms+' ms / '+r.retries].map(x=>`<td>${esc(x)}</td>`).join('')}</tr>`).join('')}</table>`);
    }
  };
}
const names={name:'名称',species:'种类',city:'地区',environment:'环境',stage:'生长阶段',note:'备注',notes:'备注',createdAt:'建立时间',updatedAt:'更新',type:'类别',date:'日期',action:'措施',title:'任务',status:'状态',dueDate:'到期',label:'候选类别',label_zh:'候选类别（中文）',confidence:'分类置信度',uncertain:'需要复核',time:'时间',content:'内容',description:'说明',location:'地点',done:'已完成'};
let canonicalZh={};
try{
  const data=JSON.parse(readFileSync(join(import.meta.dir,'data','full_classes.json'),'utf8'));
  canonicalZh=Object.fromEntries((data.classes||[]).filter(x=>x&&typeof x.code==='string').map(x=>[x.code,x.zh||x.code]));
}catch{}
const translated={...canonicalZh,bacterial_spot:'细菌性斑点病',early_blight:'早疫病',late_blight:'晚疫病',leaf_mold:'叶霉病',septoria:'斑枯病',mites:'二斑叶螨',target_spot:'靶斑病',yellow_curl:'黄化曲叶病毒病',mosaic:'花叶病毒病',healthy:'健康',watering:'浇水',fertilizing:'施肥',pruning:'修剪',repotting:'换盆',observation:'观察',other:'其他',pending:'待完成',done:'已完成'};
Object.assign(names,{kind:'操作',due:'已到期',plantName:'植株',completedAt:'完成时间'});
function details(info){
  return Object.entries(info).filter(([k,v])=>v!=null&&v!==''&&typeof v!=='object'&&!['id','plantId','photo','heatmap','top3','label_zh'].includes(k)).map(([k,v])=>{
    const shown=k==='label'?(info.label_zh||translated[v]||v):k==='confidence'?`${(v*100).toFixed(1)}%`:typeof v==='boolean'?(v?'是':'否'):Object.hasOwn(translated,v)?translated[v]:v;
    return `<b>${esc(names[k]||k)}</b>：${esc(shown)}`;
  }).join('　');
}
export function report({plant,records,visits,plans}){
  const blocks=[['叶片观察',visits],['养护记录',records],['复查计划',plans]];
  const content=blocks.map(([title,items])=>`<h2>${title}</h2>${items.map(x=>`<section>${details(x)}<div>${['photo','heatmap'].map(k=>/^\/images\/[\w-]+\.jpe?g$/i.test(x[k])?`<img src="${esc(x[k])}" alt="${k==='photo'?'原照片':'模型热力图'}">`:'').join('')}</div></section>`).join('')||'暂未记录'}`).join('');
  return page(`${plant.name} · 植物健康档案`,`${details(plant)}${content}<p>以上为观察和养护记录，不代替确诊。分类置信度不能衡量病情严重程度。</p>`);
}
export function calendar({plant,plans}){
  const clean=s=>String(s).replace(/[\\,;]/g,'\\$&').replace(/[\r\n]+/g,' ');
  const stamp=new Date().toISOString().replace(/[-:]/g,'').replace(/\.\d+Z/,'Z');
  const lines=['BEGIN:VCALENDAR','VERSION:2.0','PRODID:-//GreenWise//Care//ZH'];
  for(const p of plans){
    if(p.done||['done','completed'].includes(p.status))continue;
    const date=String(p.dueDate||p.date).slice(0,10).replaceAll('-','');
    if(!/^\d{8}$/.test(date))continue;
    lines.push('BEGIN:VEVENT',`UID:greenwise-${plant.id}-${p.id}@local`,`DTSTAMP:${stamp}`,`DTSTART;VALUE=DATE:${date}`,`SUMMARY:${clean(plant.name+' · '+p.title)}`,'END:VEVENT');
  }
  return new Response([...lines,'END:VCALENDAR',''].join('\r\n'),{headers:{'Content-Type':'text/calendar;charset=utf-8','Content-Disposition':'attachment; filename="greenwise.ics"'}});
}
