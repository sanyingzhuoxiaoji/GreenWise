// 知识库检索针对性功能测试。
// 运行: bun knowledge/test.js
// 回退算法测试: GREENWISE_DISABLE_BGE=1 bun knowledge/test.js
import fs from 'node:fs';
import { search, getSearchInfo } from './search.js';
import { entries, LABEL_NAMES } from './entries.js';

let passed = 0;
const failures = [];

function check(name, condition, detail = '') {
  if (condition) {
    passed++;
    console.log(`ok   ${name}`);
  } else {
    failures.push(`${name}${detail ? ` — ${detail}` : ''}`);
    console.log(`FAIL ${name}${detail ? ` — ${detail}` : ''}`);
  }
}

function titles(results) {
  return results.map(r => r.title).join(' | ');
}

function hasMatch(results, regex, topN = 5) {
  return results.slice(0, topN).some(r => regex.test(r.title));
}

// 1. 知识库完整性
check('条目数不少于 25', entries.length >= 25, `实际 ${entries.length}`);
check('覆盖全部 label', Object.keys(LABEL_NAMES).every(l => entries.some(e => e.labels.includes(l))));
check('所有条目有 http(s) 原文链接', entries.every(e => /^https?:\/\//.test(e.url)));

// 2. 返回契约
const contractQueries = [
  '番茄叶片上有同心轮纹的黑斑',
  '多肉多久浇一次水',
  '绿萝冬天叶子发黄怎么办',
  '龟背竹烂根',
  '喷了农药几天能摘番茄',
  '病斑出现后几天复查'
];
for (const q of contractQueries) {
  const r = await search(q);
  check(`返回 3~5 条: ${q}`, r.length >= 3 && r.length <= 5, `实际 ${r.length}`);
  check(
    `字段完整: ${q}`,
    r.every(x => typeof x.title === 'string' && typeof x.text === 'string' &&
      typeof x.url === 'string' && /^https?:\/\//.test(x.url) &&
      typeof x.score === 'number' && Number.isFinite(x.score))
  );
  check(
    `分数降序: ${q}`,
    r.every((x, i) => i === 0 || r[i - 1].score >= x.score),
    r.map(x => x.score).join(',')
  );
}

// 3. 典型问题相关性
const relevance = [
  ['番茄叶片上有同心轮纹的黑斑，边缘发黄', /早疫/, 3],
  ['番茄叶子背面长白霉，茎发黑腐烂，最近降温下雨', /晚疫|叶霉|寒潮/, 3],
  ['番茄叶背有灰色霉层，正面黄斑', /叶霉/, 2],
  ['番茄叶子上有2-3毫米灰白中心小黑点的圆斑', /斑枯/, 3],
  ['番茄果实上有小突起斑点，叶片水渍状褐斑有黄晕', /细菌性斑点/, 3],
  ['番茄上部新叶发黄变小向上卷曲，植株矮', /黄化曲叶/, 3],
  ['番茄叶片黄绿相间斑驳皱缩', /花叶/, 3],
  ['番茄叶子出现很多小白点，叶背有红蜘蛛', /叶螨/, 2],
  ['番茄叶片高温高湿出现带轮纹的靶心状病斑', /靶斑|叶斑/, 5],
  ['多肉多久浇一次水', /多肉/, 2],
  ['绿萝冬天叶子发黄怎么办', /绿萝/, 2],
  ['龟背竹叶子下垂烂根怎么救', /龟背竹/, 2],
  ['喷了农药几天能摘番茄', /安全间隔期/, 1],
  ['病斑出现后几天复查', /复查/, 3],
  ['寒潮来了番茄大棚怎么防病', /寒潮|晚疫/, 2],
  ['番茄怎么预防病虫害', /预防/, 3],
  ['绿萝和龟背竹的汁液有毒吗', /汁液安全|有毒/, 2]
];
for (const [q, re, n] of relevance) {
  const r = await search(q);
  check(`相关性(${n}): ${q}`, hasMatch(r, re, n), titles(r));
}

// 4. 全部 label 检索
const labelExpect = {
  bacterial_spot: /细菌性斑点/,
  early_blight: /早疫/,
  late_blight: /晚疫/,
  leaf_mold: /叶霉/,
  septoria: /斑枯/,
  mites: /叶螨/,
  target_spot: /靶斑/,
  yellow_curl: /黄化曲叶/,
  mosaic: /花叶/,
  healthy: /健康|多肉|绿萝|龟背竹|番茄/
};
for (const [label, re] of Object.entries(labelExpect)) {
  const r = await search('', label);
  check(`label=${label} 返回 3~5 条`, r.length >= 3 && r.length <= 5);
  check(`label=${label} 命中相关条目`, hasMatch(r, re, 3), titles(r));
}

// 4b. field-scope.json 的 18 类（六作物：两病 + 健康）检索
const fieldScopePath = new URL('../field-scope.json', import.meta.url);
const fieldScope = fs.existsSync(fieldScopePath) ? JSON.parse(fs.readFileSync(fieldScopePath, 'utf8')) : [];
const fieldExpect = {
  apple__healthy: /苹果.*健康/,
  apple__rust: /苹果锈病/,
  apple__scab: /苹果黑星病/,
  bean__healthy: /菜豆.*健康/,
  bean__halo_blight: /菜豆晕疫病/,
  bean__rust: /菜豆锈病/,
  corn__healthy: /玉米.*健康/,
  corn__northern_leaf_blight: /玉米大斑病/,
  corn__rust: /玉米锈病/,
  cucumber__healthy: /黄瓜.*健康/,
  cucumber__angular_leaf_spot: /黄瓜.*角斑病/,
  cucumber__powdery_mildew: /黄瓜白粉病/,
  grape__healthy: /葡萄.*健康/,
  grape__black_rot: /葡萄黑腐病/,
  grape__downy_mildew: /葡萄霜霉病/,
  tomato__healthy: /番茄.*健康/,
  tomato__early_blight: /番茄早疫病/,
  tomato__leaf_mold: /番茄叶霉病/
};
if (fieldScope.length) {
  check('field-scope 覆盖 18 类', fieldScope.length === 18, `实际 ${fieldScope.length}`);
  check('field-scope 各类均有检索预期', fieldScope.every(code => Object.hasOwn(fieldExpect, code)));
  for (const code of fieldScope) {
    const r = await search('', code);
    check(`field-scope label=${code} 返回 1~5 条`, r.length >= 1 && r.length <= 5);
    check(`field-scope label=${code} 命中相关条目`, hasMatch(r, fieldExpect[code], 1), titles(r));
  }
  // 明确候选时只返回该作物/病种（或健康）条目，不混入其他作物锈病或病害治疗。
  for (const [code, re] of [
    ['apple__rust', /苹果锈病/],
    ['bean__rust', /菜豆锈病/],
    ['corn__rust', /玉米锈病/],
    ['apple__healthy', /苹果.*健康/]
  ]) {
    const r = await search('', code);
    check(`明确候选 ${code} 不混入其他类别`, r.length > 0 && r.every(x => re.test(x.title)), titles(r));
  }
  const zhCandidate = await search('', '苹果锈病');
  check('中文候选 苹果锈病 精确返回', zhCandidate.length > 0 && zhCandidate.every(x => /苹果锈病/.test(x.title)), titles(zhCandidate));
  const queryCandidate = await search('苹果锈病');
  check('查询本身为类别 苹果锈病 精确返回', queryCandidate.length > 0 && queryCandidate.every(x => /苹果锈病/.test(x.title)), titles(queryCandidate));
  const regular = await search('苹果锈病怎么防治');
  check('常规无候选检索仍返回 3~5 条', regular.length >= 3 && regular.length <= 5, `实际 ${regular.length}`);
}

// 4c. 新增病种与健康类别的自然语言检索
const fieldRelevance = [
  ['苹果叶片上有黑色绒状霉层和疮痂斑', /苹果黑星病/, 2],
  ['苹果叶背长出黄色毛状物，附近有桧柏', /苹果锈病/, 2],
  ['菜豆叶片有水浸状小斑和宽黄绿色晕圈', /菜豆晕疫病/, 2],
  ['豆角叶片背面有红褐色粉末状疱斑', /菜豆锈病/, 2],
  ['玉米叶片长梭形灰褐色大斑，连阴雨有灰黑霉层', /玉米大斑病/, 2],
  ['玉米叶片上有橘黄色隆起疱斑，散出铁锈色粉', /玉米锈病/, 2],
  ['黄瓜叶片受叶脉限制的多角形水浸状病斑，有菌脓', /黄瓜.*角斑病/, 2],
  ['黄瓜叶片上出现白色粉斑连片', /黄瓜白粉病/, 2],
  ['葡萄叶片有浅褐色圆斑和黑色小点，果穗僵果', /葡萄黑腐病/, 2],
  ['葡萄叶背有白色霜霉层，叶片有油渍状黄斑', /葡萄霜霉病/, 2],
  ['苹果叶子健康没有病斑怎么观察', /苹果.*健康/, 2],
  ['菜豆健康叶片长什么样', /菜豆.*健康/, 2],
  ['玉米健康叶片怎么判断', /玉米.*健康/, 2],
  ['黄瓜健康叶片日常观察', /黄瓜.*健康/, 2],
  ['葡萄健康叶片怎么识别', /葡萄.*健康/, 2]
];
for (const [q, re, n] of fieldRelevance) {
  const r = await search(q);
  check(`相关性(${n}): ${q}`, hasMatch(r, re, n), titles(r));
}

// 5. label 加权：同一问题指定 label 后，对应条目应进入前 3
const labelBoost = await search('叶片上有斑点', 'early_blight');
check('label 加权进入前 3', hasMatch(labelBoost, /早疫/, 3), titles(labelBoost));

// 6. 空查询
const empty = await search('');
check('空查询返回空数组', Array.isArray(empty) && empty.length === 0);

// 7. 延迟
const t0 = performance.now();
await search('番茄叶子发黄卷曲是什么原因');
const elapsed = performance.now() - t0;
console.log(`info: backend=${getSearchInfo().semanticBackend}, entries=${entries.length}, lastQueryMs=${elapsed.toFixed(0)}`);
check('单次检索延迟 < 10s', elapsed < 10000, `${elapsed.toFixed(0)}ms`);

console.log(`\n${passed} passed, ${failures.length} failed`);
if (failures.length) {
  console.log('Failures:');
  for (const f of failures) console.log(' -', f);
  process.exit(1);
}
