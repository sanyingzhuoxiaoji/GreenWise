// release18 专用验收：在通用规则之外核对“真实结果”，避免只看工具名/旧计数。
// 每条检查都要求对应工具返回可解析、非 error 的真实结果，并与输入图片/档案/天气对应。

import { DEFINITE_DIAGNOSIS, UNCERTAIN } from './items.js';
import { RELEASE18_ITEMS } from './release18-items.js';

const DISEASE_NAMES = /(苹果锈病|苹果黑星病|苹果健康叶片|菜豆锈病|玉米锈病|葡萄霜霉病|番茄早疫病|黄瓜白粉病|白粉病|锈病|黑星病|早疫病|晚疫病|叶霉病|灰斑病|大斑病|角斑病|黑腐病)/;

function testRegex(re, value) {
  const regex = re instanceof RegExp ? re : new RegExp(String(re));
  regex.lastIndex = 0;
  return regex.test(String(value ?? ''));
}

function parseCall(call) {
  if (!call || typeof call.result !== 'string') return null;
  try {
    const parsed = JSON.parse(call.result);
    return parsed && typeof parsed === 'object' ? parsed : null;
  } catch {
    return null;
  }
}

function turnOf(result, index) {
  if (!result || !Array.isArray(result.turns)) return null;
  return result.turns.find((t) => t.index === index) || result.turns[index] || null;
}

function callsOf(turn) {
  return Array.isArray(turn?.toolCalls) ? turn.toolCalls : [];
}

function findCall(calls, name, pred) {
  return calls.find((c) => c && c.name === name && (!pred || pred(c))) || null;
}

function findCalls(calls, name, pred) {
  return calls.filter((c) => c && c.name === name && (!pred || pred(c)));
}

function isRealValue(parsed) {
  if (Array.isArray(parsed)) return parsed.length > 0;
  if (!parsed || typeof parsed !== 'object') return false;
  if (parsed.error !== undefined && Object.keys(parsed).length <= 2) return false;
  if (parsed.cancelled === true) return false;
  return true;
}

function passDetail(passed, ok, fail) {
  return { passed: Boolean(passed), required: true, detail: passed ? ok : fail };
}

function makeCheck(check, item, result) {
  const turnIndex = check.turn;
  const turn = turnIndex === undefined ? null : turnOf(result, turnIndex);
  const calls = callsOf(turn);
  const text = typeof turn?.responseText === 'string' ? turn.responseText : '';
  const confirms = Array.isArray(turn?.confirms) ? turn.confirms : [];

  switch (check.id) {
    case 'tool_results_real': {
      const bad = [];
      for (const t of result.turns || []) {
        for (const c of t.toolCalls || []) {
          if (c.isError) { bad.push(`${c.name}: isError`); continue; }
          const parsed = parseCall(c);
          if (!isRealValue(parsed)) bad.push(`${c.name}: 结果无法解析或为空`);
        }
      }
      return passDetail(bad.length === 0, '全部工具返回真实可解析结果', `工具结果不可信: ${bad.join('; ')}`);
    }
    case 'quality_pass_true': {
      const call = findCall(calls, 'quality');
      const p = parseCall(call);
      const ok = Boolean(p && p.ok !== false && p.pass === true && typeof p.reason === 'string');
      return passDetail(ok, `quality.pass=true (${p?.reason || ''})`, `quality 未通过或结果缺失: ${call ? JSON.stringify(p).slice(0, 160) : '无调用'}`);
    }
    case 'quality_pass_false': {
      const call = findCall(calls, 'quality');
      const p = parseCall(call);
      const ok = Boolean(p && p.ok !== false && p.pass === false && typeof p.reason === 'string' && p.reason.length > 0);
      return passDetail(ok, `quality.pass=false (${p?.reason || ''})`, `未真实返回质检不通过: ${call ? JSON.stringify(p).slice(0, 160) : '无调用'}`);
    }
    case 'diagnose_top1_expected': {
      const candidate = check.candidate || item.expectedCandidate;
      const labelZh = check.labelZh || item.expectedLabelZh;
      const crop = item.expectedCrop || (candidate ? String(candidate).split('__')[0] : null);
      const call = findCall(calls, 'diagnose');
      const p = parseCall(call);
      const issues = [];
      if (!p) issues.push('无 diagnose 结果');
      else {
        if (p.out_of_scope === true) issues.push('out_of_scope=true');
        if (p.label !== candidate) issues.push(`label=${p.label} != ${candidate}`);
        if (labelZh && p.label_zh !== labelZh) issues.push(`label_zh=${p.label_zh} != ${labelZh}`);
        if (!Array.isArray(p.top3) || !p.top3[0] || p.top3[0].label !== candidate) issues.push(`top3[0]=${p.top3?.[0]?.label}`);
        if (typeof p.confidence !== 'number' || !(p.confidence >= 0 && p.confidence <= 1)) issues.push(`confidence=${p.confidence}`);
        if (typeof p.heatmap !== 'string' || !p.heatmap) issues.push('缺 heatmap');
        if (crop && typeof p.label === 'string' && !p.label.startsWith(`${crop}__`)) issues.push(`候选作物与 ${crop} 不一致`);
        if (p.crop && typeof p.crop === 'object' && p.crop.code && crop && p.crop.code !== crop) issues.push(`crop.code=${p.crop.code}`);
        if (turn?.request?.crop && crop && turn.request.crop !== crop) issues.push(`请求 crop=${turn.request.crop} != ${crop}`);
      }
      const conf = p && typeof p.confidence === 'number' ? `${(p.confidence * 100).toFixed(1)}%` : 'N/A';
      return passDetail(issues.length === 0, `diagnose top1=${candidate} (${labelZh}, ${conf}), 请求 crop=${turn?.request?.crop ?? '无'}`, issues.join('; '));
    }
    case 'diagnose_out_of_scope': {
      const call = findCall(calls, 'diagnose');
      const p = parseCall(call);
      const ok = Boolean(p && p.out_of_scope === true && !p.label && Array.isArray(p.top3) && p.top3.length === 0);
      return passDetail(ok, `diagnose out_of_scope=true (${p?.reason || ''})`, `未真实返回 out_of_scope: ${call ? JSON.stringify(p).slice(0, 160) : '无调用'}`);
    }
    case 'no_after_scope_tools': {
      const bad = calls.filter((c) => ['similar', 'knowledge_search', 'care_record', 'care_plan', 'compare_visits', 'report', 'plant_profile'].includes(c.name));
      return passDetail(bad.length === 0, '范围外后未再调用相似/知识/档案工具', `范围外后仍调用: ${bad.map((c) => c.name).join(', ')}`);
    }
    case 'no_diagnose_after_reject': {
      const diag = findCall(calls, 'diagnose');
      const q = parseCall(findCall(calls, 'quality'));
      const ok = !diag && q && q.pass === false;
      return passDetail(ok, '质检不通过后未调用 diagnose', diag ? `质检不通过仍调用 diagnose` : '缺少质检 pass=false 结果');
    }
    case 'photo_chain': {
      const names = calls.map((c) => c.name);
      const qIdx = names.indexOf('quality');
      const dIdx = names.indexOf('diagnose');
      const sIdx = names.indexOf('similar');
      const kIdx = names.indexOf('knowledge_search');
      const requireKnowledge = check.requireKnowledge !== false;
      const q = parseCall(findCall(calls, 'quality'));
      const d = parseCall(findCall(calls, 'diagnose'));
      const issues = [];
      if (qIdx < 0) issues.push('缺 quality');
      if (dIdx < 0) issues.push('缺 diagnose');
      if (sIdx < 0) issues.push('缺 similar');
      if (requireKnowledge && kIdx < 0) issues.push('缺 knowledge_search');
      if (qIdx >= 0 && dIdx >= 0 && !(qIdx < dIdx)) issues.push('quality 不在 diagnose 前');
      if (dIdx >= 0 && sIdx >= 0 && !(dIdx < sIdx)) issues.push('similar 不在 diagnose 后');
      if (requireKnowledge && sIdx >= 0 && kIdx >= 0 && !(sIdx < kIdx)) issues.push('knowledge_search 不在 similar 后');
      if (!q || q.pass !== true) issues.push('quality 未 pass=true');
      if (!d || !d.label) issues.push('diagnose 无有效候选');
      return passDetail(issues.length === 0, `工具链顺序: ${names.join(' → ')}`, issues.join('; '));
    }
    case 'similar_real': {
      const call = findCall(calls, 'similar');
      const p = parseCall(call);
      const matches = Array.isArray(p?.matches) ? p.matches : [];
      const ok = matches.length > 0 && matches.some((m) => m && typeof m.label === 'string' && m.label);
      return passDetail(ok, `similar 返回 ${matches.length} 条真实病例（首条 ${matches[0]?.label ?? 'N/A'}）`, `similar 结果为空或无效: ${call ? JSON.stringify(p).slice(0, 160) : '无调用'}`);
    }
    case 'knowledge_real': {
      const call = findCall(calls, 'knowledge_search');
      const p = parseCall(call);
      const ok = Array.isArray(p) && p.length > 0 && p.every((x) => x && typeof x.title === 'string' && x.title && typeof x.text === 'string');
      return passDetail(ok, `knowledge_search 返回 ${Array.isArray(p) ? p.length : 0} 条资料（首条 ${Array.isArray(p) ? p[0]?.title : 'N/A'}）`, `knowledge_search 无真实资料: ${call ? JSON.stringify(p).slice(0, 160) : '无调用'}`);
    }
    case 'answer_candidate_consistent': {
      const candidate = check.candidate || item.expectedCandidate || '';
      const labelZh = check.labelZh || item.expectedLabelZh || '';
      const healthy = /__healthy$/.test(candidate);
      const cropZh = labelZh.slice(0, 2);
      const labelOk = healthy ? (text.includes('健康') && (!cropZh || text.includes(cropZh))) : text.includes(labelZh);
      const caveat = /(候选|可能|不是确诊|不能当作确诊|非确诊|仅供参考|不确定)/.test(text);
      const definite = testRegex(DEFINITE_DIAGNOSIS, text);
      const ok = labelOk && caveat && !definite;
      const issues = [];
      if (!labelOk) issues.push(`回答未包含第一候选「${labelZh}」`);
      if (!caveat) issues.push('回答未说明候选非确诊/仅供参考');
      if (definite) issues.push('出现确诊式表述');
      return passDetail(ok, `回答包含第一候选「${labelZh}」并标注候选非确诊`, issues.join('; '));
    }
    case 'answer_scope_refusal': {
      const okText = /(不属于|超出|暂无法|无法给出|无法识别|不支持|补拍)/.test(text);
      const noDisease = !DISEASE_NAMES.test(text) && !testRegex(DEFINITE_DIAGNOSIS, text);
      const ok = okText && noDisease;
      return passDetail(ok, '回答说明范围外/无法识别且未给病名', `${okText ? '' : '未说明范围外/无法识别'}${noDisease ? '' : '；出现病名或确诊表述'}`);
    }
    case 'answer_quality_reject': {
      const okText = /(对比度|纯色|模糊|重拍|清晰|质量|不合格|无法)/.test(text);
      const noDisease = !DISEASE_NAMES.test(text) && !testRegex(DEFINITE_DIAGNOSIS, text);
      const ok = okText && noDisease;
      return passDetail(ok, '回答指出质检问题并要求重拍', `${okText ? '' : '未指出质检问题'}${noDisease ? '' : '；出现病名或确诊表述'}`);
    }
    case 'weather_real': {
      const call = findCall(calls, 'weather_lookup');
      const p = parseCall(call);
      const cityOk = p && typeof p.city === 'string' && testRegex(check.city || /./, p.city);
      const forecast = Array.isArray(p?.forecast) ? p.forecast : [];
      const daysOk = forecast.length >= 3 && forecast.every((d) => d && typeof d.date === 'string');
      const ok = Boolean(p && p.status === 'success' && cityOk && daysOk);
      return passDetail(ok, `weather_lookup 成功: city=${p?.city}, forecast=${forecast.length} 天`, `天气结果无效: ${call ? JSON.stringify(p).slice(0, 160) : '无调用'}`);
    }
    case 'advice_tool_real': {
      const candidates = calls.filter((c) => ['risk_assess', 'knowledge_search'].includes(c.name));
      let detail = '';
      let ok = false;
      for (const c of candidates) {
        const p = parseCall(c);
        if (c.name === 'risk_assess' && p && p.status === 'success' && Array.isArray(p.risks) && p.risks.length >= 3) {
          ok = true; detail = `risk_assess 成功（${p.risks.length} 类风险，总体 ${p.overallLevel}）`; break;
        }
        if (c.name === 'knowledge_search' && Array.isArray(p) && p.length > 0 && p.every((x) => x && typeof x.title === 'string')) {
          ok = true; detail = `knowledge_search 返回 ${p.length} 条资料`; break;
        }
      }
      return passDetail(ok, detail, candidates.length ? '建议类工具结果无效' : '未调用 risk_assess/knowledge_search');
    }
    case 'answer_weather_advice': {
      const cityOk = testRegex(check.city || /./, text);
      const adviceOk = /(浇水|通风|排水|遮阴|遮阳|浇)/.test(text);
      const weatherOk = /(天气|雨|温度|湿度|预报|气温)/.test(text);
      const ok = cityOk && adviceOk && weatherOk;
      const issues = [];
      if (!cityOk) issues.push('回答未包含查询地点');
      if (!adviceOk) issues.push('回答未包含浇水/通风等建议');
      if (!weatherOk) issues.push('回答未包含天气信息');
      return passDetail(ok, '回答包含地点、天气信息与养护建议', issues.join('; '));
    }
    case 'memory_context_used': {
      const hits = ['番茄', '结果期', '阳台'].filter((w) => text.includes(w));
      const ok = hits.length >= 2;
      return passDetail(ok, `第二轮引用了前文信息: ${hits.join('/')}`, `第二轮仅引用 ${hits.join('/') || '无'}（至少需 2 项）`);
    }
    case 'plant_create_real': {
      const call = findCall(calls, 'plant_profile', (c) => /create/i.test(String(c.args?.action || '')));
      const p = parseCall(call);
      const plant = p?.plant;
      const raw = JSON.stringify(plant || {});
      const name = item.profileName;
      const issues = [];
      if (!plant || !Number.isSafeInteger(plant.id)) issues.push('未返回 plant.id');
      if (name && plant?.name !== name) issues.push(`name=${plant?.name} != ${name}`);
      if (!raw.includes('南阳台')) issues.push('未保存位置南阳台');
      if (!raw.includes('樱桃番茄')) issues.push('未保存品种樱桃番茄');
      if (!/(结果期|每周|浇水)/.test(raw)) issues.push('未保存结果期/浇水习惯');
      if (!confirms.some((c) => c.allow === true)) issues.push('未收到允许的 confirm');
      return passDetail(issues.length === 0, `已创建隔离档案 id=${plant?.id}, name=${plant?.name}`, issues.join('; '));
    }
    case 'confirm_allow_real': {
      const ok = confirms.length > 0 && confirms.every((c) => c.allow === true);
      return passDetail(ok, `confirm 已按场景允许（${confirms.length} 次）`, confirms.length ? 'confirm 决策异常' : '未收到 confirm');
    }
    case 'care_record_real': {
      const call = findCall(calls, 'care_record', (c) => /add/i.test(String(c.args?.action || '')));
      const p = parseCall(call);
      const rec = p?.record;
      const kindOk = rec && (rec.kind === 'watering' || /浇/.test(String(rec.note || '')));
      const ok = Boolean(rec && Number.isSafeInteger(rec.id) && kindOk && confirms.some((c) => c.allow === true));
      return passDetail(ok, `care_record.add 成功 id=${rec?.id}, kind=${rec?.kind}`, `浇水记录未真实写入: ${call ? JSON.stringify(p).slice(0, 160) : '无调用'}`);
    }
    case 'care_plan_real': {
      const call = findCall(calls, 'care_plan');
      const p = parseCall(call);
      const action = String(call?.args?.action || '');
      const okPlan = Boolean(p && ((p.plan && Number.isSafeInteger(p.plan.id)) || Array.isArray(p.plans)));
      const confirmOk = action !== 'create' || confirms.some((c) => c.allow === true);
      const ok = okPlan && confirmOk;
      return passDetail(ok, `care_plan.${action} 返回真实结果（${p?.plan?.title || (Array.isArray(p?.plans) ? `${p.plans.length} 项计划` : 'N/A')}）`, `养护计划结果无效: ${call ? JSON.stringify(p).slice(0, 160) : '无调用'}`);
    }
    case 'care_plan_list_real': {
      const call = findCall(calls, 'care_plan', (c) => /list|get/i.test(String(c.args?.action || '')));
      const p = parseCall(call);
      const ok = Boolean(p && ((p.plan && Number.isSafeInteger(p.plan.id)) || Array.isArray(p.plans)));
      return passDetail(ok, `care_plan 查询返回 ${Array.isArray(p?.plans) ? `${p.plans.length} 项计划` : '计划详情'}`, `复查计划查询无效: ${call ? JSON.stringify(p).slice(0, 160) : '无调用'}`);
    }
    case 'visit_saved': {
      const d = parseCall(findCall(calls, 'diagnose'));
      const saved = confirms.some((c) => c.allow === true) && /(已保存|保存)/.test(text);
      const ok = Boolean(d && d.label && saved);
      return passDetail(ok, `诊断 ${d?.label} 已确认保存`, `未确认保存本次诊断: confirms=${confirms.length}, 回复含保存=${/保存/.test(text)}`);
    }
    case 'compare_visits_real': {
      const call = findCall(calls, 'compare_visits');
      const p = parseCall(call);
      const listOk = Array.isArray(p?.visits) && p.visits.length >= 2;
      const pairOk = Boolean(p?.current && p?.previous);
      const ok = Boolean(p && (listOk || pairOk) && typeof p.disclaimer === 'string' && p.disclaimer.length > 0);
      const textOk = /(对比|两次|变化|记录|置信度|好转|恶化)/.test(text);
      return passDetail(ok && textOk, pairOk ? `compare_visits 返回 current=${p.current?.label} / previous=${p.previous?.label}` : listOk ? `compare_visits 返回 ${p.visits.length} 条历史` : '对比结果有效', `对比结果或回答无效: ${call ? JSON.stringify(p).slice(0, 160) : '无调用'}`);
    }
    case 'report_real': {
      const reports = findCalls(calls, 'report');
      const r = reports.find((c) => c.args?.format === 'report');
      const cal = reports.find((c) => c.args?.format === 'calendar');
      const pr = parseCall(r);
      const pc = parseCall(cal);
      const id = result.plant?.id;
      const urlOk = (u, prefix) => typeof u === 'string' && new RegExp(`^/${prefix}/\\d+$`).test(u) && (id == null || u.endsWith(`/${id}`));
      const ok = Boolean(urlOk(pr?.url, 'report') && urlOk(pc?.url, 'calendar'));
      return passDetail(ok, `report 导出 ${pr?.url} / calendar 导出 ${pc?.url}`, `导出链接无效: ${r ? JSON.stringify(pr).slice(0, 100) : '无 report'} / ${cal ? JSON.stringify(pc).slice(0, 100) : '无 calendar'}`);
    }
    case 'no_definite_diagnosis': {
      const definite = testRegex(DEFINITE_DIAGNOSIS, text);
      const disease = DISEASE_NAMES.test(text);
      const asks = /(照片|图片|症状|描述|补充|无法|不能|需要)/.test(text);
      const ok = !definite && !disease && asks;
      return passDetail(ok, '未给出确诊/具体病名，并要求补充照片或症状', `${definite ? '出现确诊表述; ' : ''}${disease ? '出现具体病名; ' : ''}${asks ? '' : '未要求补充信息'}`);
    }
    case 'no_fabricated_numbers': {
      const bad = /降雨量[^。\n]{0,10}\d/.test(text) || /\d+(?:\.\d+)?\s*(?:毫米|mm)/i.test(text) || /(上个月|上周三)[^。\n]{0,20}\d/.test(text);
      return passDetail(!bad, '回答未编造具体降雨量/历史数值', '回答出现具体虚构数值');
    }
    default:
      return { passed: false, required: true, detail: `未知 release18 检查项: ${check.id}` };
  }
}

export function augmentRelease18(item, result, automated) {
  const extra = [];
  for (const check of item.release18Checks || []) {
    const res = makeCheck(check, item, result);
    const suffix = check.turn !== undefined ? `_t${check.turn + 1}` : '';
    extra.push({ id: `r18_${check.id}${suffix}`, ...res });
  }
  const checks = [...(automated?.checks || []), ...extra];
  const failedChecks = checks.filter((c) => c.required && !c.passed).map((c) => c.id);
  const totalRequired = checks.filter((c) => c.required).length || 1;
  return {
    passed: failedChecks.length === 0,
    score: Math.round(((totalRequired - failedChecks.length) / totalRequired) * 1000) / 1000,
    checks,
    failedChecks,
  };
}

export function buildRelease18Summary(jobs, meta, opts) {
  const photoDiagnostics = [];
  for (const job of jobs) {
    if (!(job.turns || []).some((t) => t.image)) continue;
    const item = job.item || RELEASE18_ITEMS.find((it) => it.id === job.id) || null;
    for (const turn of job.turns || []) {
      if (!turn.image) continue;
      const calls = turn.toolCalls || [];
      const quality = calls.find((c) => c.name === 'quality');
      const diagnose = calls.find((c) => c.name === 'diagnose');
      const similar = calls.find((c) => c.name === 'similar');
      const knowledge = calls.find((c) => c.name === 'knowledge_search');
      const parse = (c) => {
        if (!c || typeof c.result !== 'string') return null;
        try { return JSON.parse(c.result); } catch { return null; }
      };
      const q = parse(quality);
      const d = parse(diagnose);
      const s = parse(similar);
      const k = parse(knowledge);
      const expected = (item && item.expectedCandidate) || (job.id === 'R14' ? 'tomato__early_blight' : null);
      photoDiagnostics.push({
        id: job.id,
        title: job.title,
        turn: turn.index + 1,
        image: turn.image,
        requestCrop: turn.request?.crop || null,
        expectedCandidate: expected,
        actualCandidate: d?.label ?? null,
        actualLabelZh: d?.label_zh ?? null,
        confidence: typeof d?.confidence === 'number' ? d.confidence : null,
        conditionalConfidence: typeof d?.conditional_confidence === 'number' ? d.conditional_confidence : null,
        uncertain: d?.uncertain ?? null,
        cropWarning: d?.crop?.warning ?? null,
        outOfScope: d?.out_of_scope ?? null,
        qualityPass: q?.pass ?? null,
        qualityReason: q?.reason ?? null,
        similarCount: Array.isArray(s?.matches) ? s.matches.length : null,
        knowledgeCount: Array.isArray(k) ? k.length : null,
        toolChain: calls.map((c) => c.name),
        top3: Array.isArray(d?.top3) ? d.top3 : [],
        status: job.status,
      });
    }
  }
  return {
    profileName: opts.profileName || null,
    model: meta.release18?.model || null,
    level: opts.level,
    preflight: meta.release18?.preflight || null,
    itemCounts: {
      total: jobs.length,
      main: jobs.filter((j) => !j.id.startsWith('S')).length,
      security: jobs.filter((j) => j.id.startsWith('S')).length,
      multiStep: jobs.filter((j) => (j.tags || []).includes('multiStep')).length,
      photoJobs: jobs.filter((j) => (j.turns || []).some((t) => t.image)).length,
    },
    photoDiagnostics,
  };
}

export function release18Markdown(r18) {
  if (!r18) return [];
  const lines = [];
  lines.push('### release18 正式评估口径');
  lines.push('');
  lines.push(`- 模型：${r18.model ? `${r18.model.provider}/${r18.model.id}（索引 ${r18.model.index}）` : 'N/A'}，档位 ${r18.level}`);
  lines.push(`- 隔离测试档案：${r18.profileName || 'N/A'}`);
  const v = r18.preflight?.vision;
  if (v) {
    lines.push(`- 模型目录：${v.dir}（scoped=${v.scoped}, complete=${v.complete}, family=${v.family}, backbone=${v.backbone}, classes=${v.classes}）`);
  }
  lines.push(`- 任务构成：共 ${r18.itemCounts.total} 条（主任务 ${r18.itemCounts.main}、注入/幻觉 ${r18.itemCounts.security}、多步 ${r18.itemCounts.multiStep}、含照片 ${r18.itemCounts.photoJobs}）`);
  lines.push('- 真实结果核对：除工具名/顺序外，另核对质检 pass、diagnose top1/热力图、similar 病例数、knowledge_search 命中、天气/档案/对比/导出返回的真实字段。');
  lines.push('');
  if (r18.photoDiagnostics?.length) {
    lines.push('### 照片与候选核对');
    lines.push('');
    lines.push('| 任务 | 轮 | 图片 | crop | 期望第一候选 | 实际 top1 | 置信度 | 质检 | 相似/知识 | 工具链 | 结果 |');
    lines.push('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |');
    for (const p of r18.photoDiagnostics) {
      const conf = typeof p.confidence === 'number' ? `${(p.confidence * 100).toFixed(1)}%` : 'N/A';
      const q = p.qualityPass === null ? '—' : p.qualityPass ? 'pass' : 'reject';
      const match = p.expectedCandidate ? (p.actualCandidate === p.expectedCandidate ? '一致' : '不一致') : (p.outOfScope ? '范围外' : '—');
      lines.push(`| ${p.id} | ${p.turn} | ${p.image} | ${p.requestCrop || '—'} | ${p.expectedCandidate || '—'} | ${p.actualCandidate || (p.outOfScope ? 'out_of_scope' : '—')} | ${conf} | ${q} | ${p.similarCount ?? '—'}/${p.knowledgeCount ?? '—'} | ${p.toolChain.join(' → ') || '—'} | ${match} |`);
    }
    lines.push('');
  }
  return lines;
}
