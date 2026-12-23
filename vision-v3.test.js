import {test,expect,afterAll} from 'bun:test';
import {createHash} from 'node:crypto';
import {copyFileSync,mkdirSync,mkdtempSync,rmSync,writeFileSync,readFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';

const tempRoot=mkdtempSync(join(tmpdir(),'greenwise-v3-test-'));
const modelsRoot=join(tempRoot,'artifacts');
const FIELD_CLASSES=[
  {code:'apple__scab',zh:'苹果黑星病',crop:'Apple',crop_zh:'苹果'},
  {code:'bean__halo_blight',zh:'菜豆晕疫病',crop:'bean',crop_zh:'菜豆'},
  {code:'corn__rust',zh:'玉米锈病',crop:'corn',crop_zh:'玉米'},
  {code:'cucumber__angular_leaf_spot',zh:'黄瓜角斑病',crop:'cucumber',crop_zh:'黄瓜'},
  {code:'grape__black_rot',zh:'葡萄黑腐病',crop:'grape',crop_zh:'葡萄'},
  {code:'tomato__early_blight',zh:'番茄早疫病',crop:'Tomato',crop_zh:'番茄'}
];
const FULL_CLASSES=[
  {code:'apple__apple_scab',zh:'苹果黑星病',crop:'Apple',crop_zh:'苹果'},
  {code:'potato__late_blight',zh:'马铃薯晚疫病',crop:'Potato',crop_zh:'马铃薯'},
  {code:'tomato__early_blight',zh:'番茄早疫病',crop:'Tomato',crop_zh:'番茄'}
];
const names=['best.pt','label_map.json','calibration.json','metrics.json','cases.json','case_library.npz'];

for(const file of ['vision.js','memory.js','exports.js'])
  copyFileSync(join(import.meta.dir,file),join(tempRoot,file));
mkdirSync(join(tempRoot,'data'),{recursive:true});
writeFileSync(join(tempRoot,'data','field_classes.json'),JSON.stringify({classes:FIELD_CLASSES}));
writeFileSync(join(tempRoot,'data','full_classes.json'),JSON.stringify({classes:FULL_CLASSES}));

const {visionComplete,visionMeta}=await import(pathToFileURL(join(tempRoot,'vision.js')).href);
const {openMemory}=await import(pathToFileURL(join(tempRoot,'memory.js')).href);
const {report}=await import(pathToFileURL(join(tempRoot,'exports.js')).href);

afterAll(()=>rmSync(tempRoot,{recursive:true,force:true}));

function makeModel(name,{classes,dataCsv,backbone,ood=false}){
  const dir=join(modelsRoot,name);
  mkdirSync(dir,{recursive:true});
  for(const file of names)writeFileSync(join(dir,file),`content-${name}-${file}`);
  writeFileSync(join(dir,'label_map.json'),JSON.stringify({classes:classes.map((item,index)=>({index,code:item.code,zh:item.zh}))}));
  writeFileSync(join(dir,'metrics.json'),JSON.stringify({config:{...(backbone?{backbone}:{}),data_csv:dataCsv}}));
  if(ood)writeFileSync(join(dir,'ood_reference.npz'),`ood-${name}`);
  const files={};
  for(const file of ood?[...names,'ood_reference.npz']:names){
    const data=readFileSync(join(dir,file));
    files[file]={size:data.length,sha256:createHash('sha256').update(data).digest('hex')};
  }
  writeFileSync(join(dir,'manifest.json'),JSON.stringify({schema:1,files}));
  return dir;
}

function withVisionDir(dir,fn){
  const previous=process.env.GREENWISE_VISION_DIR;
  try{
    process.env.GREENWISE_VISION_DIR=dir;
    return fn();
  }finally{
    if(previous===undefined)delete process.env.GREENWISE_VISION_DIR;else process.env.GREENWISE_VISION_DIR=previous;
  }
}

test('V3 显式目录识别为 field，跨平台解析 Windows data_csv 并生成六作物',()=>{
  const dir=makeModel('M1_resnet18_final',{classes:FIELD_CLASSES,dataCsv:'D:\\通识\\智能数据分析\\期末综合作业\\GreenWise\\data\\field_split.csv'});
  const meta=withVisionDir(dir,()=>visionMeta());
  expect(meta.complete).toBe(true);
  expect(meta.family).toBe('field');
  expect(meta.backbone).toBe('resnet18');
  expect(meta.classes).toBe(6);
  expect(meta.labels['bean__halo_blight']).toBe('菜豆晕疫病');
  expect(meta.crops).toEqual([
    {code:'apple',zh:'苹果'},{code:'bean',zh:'菜豆'},{code:'corn',zh:'玉米'},
    {code:'cucumber',zh:'黄瓜'},{code:'grape',zh:'葡萄'},{code:'tomato',zh:'番茄'}
  ]);

  const m2=makeModel('M2_efficientnet_b0_final',{classes:FIELD_CLASSES,dataCsv:'data/field_split.csv',backbone:'efficientnet_b0'});
  const m2Meta=withVisionDir(m2,()=>visionMeta());
  expect(m2Meta.family).toBe('field');
  expect(m2Meta.backbone).toBe('efficientnet_b0');
});

test('默认多作物与旧番茄模型仍识别各自 family、backbone 和作物',()=>{
  const multi=makeModel('vision_multi',{classes:FULL_CLASSES,dataCsv:'data/full_split.csv'});
  const multiMeta=withVisionDir(multi,()=>visionMeta());
  expect(multiMeta.complete).toBe(true);
  expect(multiMeta.family).toBe('multi');
  expect(multiMeta.backbone).toBe('resnet18');
  expect(multiMeta.crops).toEqual([{code:'apple',zh:'苹果'},{code:'potato',zh:'马铃薯'},{code:'tomato',zh:'番茄'}]);

  const tomato=makeModel('legacy-tomato',{classes:[{code:'early_blight',zh:'早疫病'},{code:'healthy',zh:'健康'}],dataCsv:'data/split.csv'});
  const tomatoMeta=withVisionDir(tomato,()=>visionMeta());
  expect(tomatoMeta.family).toBe('tomato');
  expect(tomatoMeta.backbone).toBe('resnet18');
  expect(tomatoMeta.crops).toEqual([{code:'tomato',zh:'番茄'}]);
});

test('manifest 兼容六项旧清单并校验新增 OOD 条目',()=>{
  const legacy=makeModel('six-item',{classes:FULL_CLASSES,dataCsv:'data/full_split.csv'});
  expect(visionComplete(legacy)).toBe(true);
  const dir=makeModel('with-ood',{classes:FULL_CLASSES,dataCsv:'data/full_split.csv',ood:true});
  expect(visionComplete(dir)).toBe(true);
  writeFileSync(join(dir,'ood_reference.npz'),'tampered-ood-bank');
  expect(visionComplete(dir)).toBe(false);
});

test('档案写入接受 V3 字段标签、V2 标签与旧番茄标签，导出报告显示中文',async()=>{
  const memory=openMemory(':memory:');
  try{
    const plant=memory.run('plant_profile',{action:'create',name:'V3 测试'}).plant;
    const field=memory.record(plant.id,{label:'bean__halo_blight',confidence:0.82,uncertain:false,photo:'/images/a.jpg',top3:[{label:'apple__scab',confidence:0.1},{label:'early_blight',confidence:0.08}]});
    expect(field.label).toBe('bean__halo_blight');
    expect(field.top3[0].label).toBe('apple__scab');
    const cucumber=memory.record(plant.id,{label:'cucumber__angular_leaf_spot',confidence:0.76,top3:[{label:'healthy',confidence:0.2}]});
    expect(cucumber.label).toBe('cucumber__angular_leaf_spot');
    const legacy=memory.record(plant.id,{label:'early_blight',confidence:0.7,top3:[{label:'healthy',confidence:0.3}]});
    expect(legacy.label).toBe('early_blight');
    const visits=memory.report(plant.id).visits;
    expect(visits.map(v=>v.label)).toEqual(['early_blight','cucumber__angular_leaf_spot','bean__halo_blight']);
    expect(()=>memory.record(plant.id,{label:'not_a_real_label',confidence:0.5})).toThrow('label 不支持');
    const html=await report({plant,records:[],visits,plans:[]}).text();
    expect(html).toContain('菜豆晕疫病');
    expect(html).toContain('黄瓜角斑病');
    expect(html).toContain('早疫病');
  }finally{
    memory.close();
  }
});
