import {weather} from './weather.js';

const DEFAULT_CITY = '杨浦区';
const HISTORY_URL = 'https://uapis.cn/api/v1/misc/weather/history';
const TIMEOUT_MS = 10000;

const cityParam = {
  type: 'string',
  maxLength: 50,
  description: '城市或区名，例如杨浦区、杭州；省略时默认上海杨浦区'
};

export const environmentTools = [
  {
    name: 'weather_lookup',
    label: '天气预报查询',
    description: '查询城市或区的实时天气、逐小时和逐日预报。没有地点时默认上海杨浦区。',
    parameters: {type: 'object', properties: {city: cityParam}, additionalProperties: false}
  },
  {
    name: 'weather_history',
    label: '历史天气查询',
    description: '查询城市或区最近7天（不含今天）的历史天气，包括每日天气、最高/最低气温、降水量和降水小时数。没有地点时默认上海杨浦区。',
    parameters: {type: 'object', properties: {city: cityParam}, additionalProperties: false}
  },
  {
    name: 'risk_assess',
    label: '环境风险提示',
    description: '根据未来七日实时天气预报，按固定规则提示排水、高湿和温度三类环境养护风险，并标明规则来源；结果不是发病概率，也不是病害诊断。没有地点时默认上海杨浦区。',
    parameters: {type: 'object', properties: {city: cityParam}, additionalProperties: false}
  }
];

const RULES = [
  {
    risk: 'drainage',
    label: '排水/积水风险',
    high: '日降水量 ≥ 10 mm，或天气现象含大雨/暴雨/雷阵雨/冰雹',
    medium: '日降水量 0.1–9.9 mm，或降水概率 ≥ 60%，或天气现象含雨/雪',
    low: '降水概率 30%–59% 且无上述信号',
    none: '其余情况'
  },
  {
    risk: 'high_humidity',
    label: '高湿风险',
    high: '日相对湿度 ≥ 90%，或连续 3 天及以上日相对湿度 ≥ 80%',
    medium: '日相对湿度 80%–89%',
    none: '日相对湿度 < 80%'
  },
  {
    risk: 'temperature',
    label: '温度风险',
    high: '日最高温 ≥ 35°C，或日最低温 ≤ 0°C',
    medium: '日最高温 30–34.9°C，或日最低温 0.1–5°C',
    low: '日最低温 5.1–10°C',
    none: '其余情况'
  }
];

const RULE_SOURCE =
  'GreenWise 环境养护规则 v1：依据一般家庭园艺中排水、高湿通风和温度管理的常识自定阈值，' +
  '不是气象部门灾害预警标准，也不是植物病害预测模型。';

const NOTICE =
  '以下等级表示天气预报触发的环境养护风险（高/中/低/无），不是植物发病概率，也不构成病害诊断；' +
  '实际是否发病还取决于植物种类、盆土、通风和养护方式。';

const ADVICE = {
  drainage: '检查花盆底孔和托盘是否通畅；预报有雨时把露天盆栽移到避雨处或临时遮盖，雨后及时倒掉托盘积水，避免盆土长期浸泡。',
  high_humidity: '加强通风，暂缓按固定频率浇水，等盆土表层变干再浇；避免叶面长时间积水，室内可适当除湿。',
  temperature: '高温时遮阴通风并避开正午浇水；低温时把不耐寒植物移入室内或加覆盖保温，避免冷风直吹和盆土结冰。'
};

const LEVEL_RANK = {无: 0, 低: 1, 中: 2, 高: 3, 未知: -1};
const num = value => typeof value === 'number' && Number.isFinite(value) ? value : null;
const round = (value, digits = 1) => Math.round(value * 10 ** digits) / 10 ** digits;

function cityFrom(args) {
  if (args == null) args = {};
  if (typeof args !== 'object' || Array.isArray(args)) throw new Error('工具参数不正确');
  if (Object.keys(args).some(key => key !== 'city')) throw new Error('工具参数不正确');
  if (args.city === undefined || args.city === null) return DEFAULT_CITY;
  if (typeof args.city !== 'string') throw new Error('请输入有效的城市或区名');
  const city = args.city.trim();
  if (!city) throw new Error('请输入有效的城市或区名');
  if (city.length > 50) throw new Error('地点名称过长，请精简后重试');
  return city;
}

function abortError(signal, label) {
  return signal?.aborted
    ? new Error(`${label}查询已取消`)
    : new Error(`${label}查询超时，请稍后重试`);
}

function historyCandidates(city) {
  const candidates = [city];
  const stripped = city.replace(/^(北京|上海|天津|重庆)市?/, '').trim();
  if (stripped && !candidates.includes(stripped)) candidates.push(stripped);
  const afterCity = city.replace(/^.*?市/, '').trim();
  if (afterCity && !candidates.includes(afterCity)) candidates.push(afterCity);
  return candidates;
}

async function weatherHistory(city, signal) {
  if (signal?.aborted) throw new Error('历史天气查询已取消');

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  const cancel = () => controller.abort();
  signal?.addEventListener('abort', cancel, {once: true});
  const failure = () => abortError(signal, '历史天气');

  try {
    let resolvedCity = city;
    let data = null;
    let lastError = new Error('未找到该地点，请检查城市或区名');

    for (const candidate of historyCandidates(city)) {
      const url = new URL(HISTORY_URL);
      url.search = new URLSearchParams({city: candidate, days: '7'});

      let resp;
      try {
        resp = await fetch(url, {
          signal: controller.signal,
          headers: {Accept: 'application/json'}
        });
      } catch {
        if (controller.signal.aborted) throw failure();
        throw new Error('无法连接历史天气服务，请检查网络后重试');
      }

      if (!resp.ok) {
        if (resp.status === 404 || resp.status === 400) {
          lastError = new Error('未找到该地点，请检查城市或区名');
          continue;
        }
        throw new Error('历史天气服务暂时不可用，请稍后重试');
      }

      let parsed;
      try {
        parsed = await resp.json();
      } catch {
        if (controller.signal.aborted) throw failure();
        throw new Error('历史天气数据解析失败，请稍后重试');
      }

      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        throw new Error('历史天气数据异常，请稍后重试');
      }
      if (parsed.error === 'LOCATION_NOT_FOUND') {
        lastError = new Error('未找到该地点，请检查城市或区名');
        continue;
      }

      data = parsed;
      resolvedCity = candidate;
      break;
    }

    if (!data) throw lastError;

    const rawDaily = Array.isArray(data.daily) ? data.daily : [];
    const daily = rawDaily
      .filter(day => day && typeof day.date === 'string' && day.date)
      .map(day => ({
        date: day.date,
        weather: typeof day.weather === 'string' ? day.weather : null,
        weatherCode: num(day.weather_code),
        tempMax: num(day.temp_max),
        tempMin: num(day.temp_min),
        precipitationMm: num(day.precipitation),
        rainMm: num(day.rain),
        snowfall: num(day.snowfall),
        precipitationHours: num(day.precipitation_hours),
        rained: typeof day.rained === 'boolean' ? day.rained : null
      }))
      .sort((a, b) => a.date.localeCompare(b.date));

    if (!daily.length) throw new Error('历史天气数据暂时不可用，请稍后重试');

    const summary = data.summary && typeof data.summary === 'object' ? data.summary : {};
    const knownSum = values => {
      const known = values.filter(value => value !== null);
      return known.length ? round(known.reduce((total, value) => total + value, 0)) : null;
    };
    const maxRain = daily.reduce((best, day) => {
      if (day.rainMm === null) return best;
      return !best || day.rainMm > best.rainMm ? {date: day.date, rainMm: day.rainMm} : best;
    }, null);

    return {
      city: resolvedCity,
      status: 'success',
      source: 'uapis.cn 历史天气接口',
      period: {
        start: typeof summary.start_date === 'string' ? summary.start_date : daily[0].date,
        end: typeof summary.end_date === 'string' ? summary.end_date : daily.at(-1).date,
        days: daily.length
      },
      summary: {
        rainyDays: num(summary.rainy_days) ?? daily.filter(day => day.rained === true).length,
        precipitationDays: num(summary.precipitation_days) ??
          daily.filter(day => (day.precipitationMm ?? 0) > 0).length,
        totalRainMm: num(summary.total_rain) ?? knownSum(daily.map(day => day.rainMm)),
        totalPrecipitationMm: num(summary.total_precipitation) ??
          knownSum(daily.map(day => day.precipitationMm)),
        maxDailyRainMm: num(summary.max_daily_rain) ?? maxRain?.rainMm ?? null,
        maxDailyRainDate: typeof summary.max_daily_rain_date === 'string'
          ? summary.max_daily_rain_date
          : maxRain && maxRain.rainMm > 0 ? maxRain.date : null
      },
      units: {temperature: '°C', precipitation: 'mm', precipitationHours: '小时'},
      daily
    };
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', cancel);
  }
}

function forecastText(day) {
  const parts = [day.weather_day, day.weather_night].filter(part => typeof part === 'string' && part);
  return [...new Set(parts)].join('/');
}

function maxLevel(levels) {
  const known = levels.filter(level => level !== '未知');
  if (!known.length) return '未知';
  return known.reduce((best, level) => LEVEL_RANK[level] > LEVEL_RANK[best] ? level : best, '无');
}

function assessForecast(city, forecast) {
  const days = forecast.slice(0, 7).map(day => {
    const text = forecastText(day);
    const tempMax = num(day.temp_max);
    const tempMin = num(day.temp_min);
    const humidity = num(day.humidity);
    const precip = num(day.precip);
    const pop = num(day.pop);

    let drainage = '无';
    let drainageEvidence = [];
    if (precip === null && pop === null && !text) {
      drainage = '未知';
      drainageEvidence.push('缺少降水和天气数据');
    } else if ((precip !== null && precip >= 10) || /大雨|暴雨|雷阵雨|雷暴|冰雹/.test(text)) {
      drainage = '高';
    } else if ((precip !== null && precip > 0) || (pop !== null && pop >= 60) || /雨|雪/.test(text)) {
      drainage = '中';
    } else if (pop !== null && pop >= 30) {
      drainage = '低';
    }
    if (text) drainageEvidence.push(`天气：${text}`);
    if (precip !== null) drainageEvidence.push(`降水量 ${precip} mm`);
    if (pop !== null) drainageEvidence.push(`降水概率 ${pop}%`);

    let highHumidity = '未知';
    const humidityEvidence = [];
    if (humidity !== null) {
      highHumidity = humidity >= 90 ? '高' : humidity >= 80 ? '中' : '无';
      humidityEvidence.push(`湿度 ${humidity}%`);
    } else {
      humidityEvidence.push('缺少湿度数据');
    }

    let temperature = '未知';
    const temperatureEvidence = [];
    if (tempMax === null && tempMin === null) {
      temperatureEvidence.push('缺少气温数据');
    } else {
      if ((tempMax !== null && tempMax >= 35) || (tempMin !== null && tempMin <= 0)) {
        temperature = '高';
      } else if ((tempMax !== null && tempMax >= 30) || (tempMin !== null && tempMin > 0 && tempMin <= 5)) {
        temperature = '中';
      } else if (tempMin !== null && tempMin > 5 && tempMin <= 10) {
        temperature = '低';
      } else {
        temperature = '无';
      }
      if (tempMax !== null) temperatureEvidence.push(`最高温 ${tempMax}°C`);
      if (tempMin !== null) temperatureEvidence.push(`最低温 ${tempMin}°C`);
    }

    return {
      date: day.date,
      weather: text || null,
      tempMax,
      tempMin,
      humidity,
      precip,
      pop,
      levels: {drainage, highHumidity, temperature},
      evidence: {drainage: drainageEvidence.join('；'), highHumidity: humidityEvidence.join('；'), temperature: temperatureEvidence.join('；')}
    };
  });

  // 连续 3 天及以上湿度 ≥ 80% 时，将这段日期的高湿等级提升为“高”。
  let runStart = -1;
  for (let i = 0; i <= days.length; i++) {
    const humid = i < days.length && days[i].humidity !== null && days[i].humidity >= 80;
    if (humid) {
      if (runStart < 0) runStart = i;
    } else if (runStart >= 0) {
      const length = i - runStart;
      if (length >= 3) {
        for (let j = runStart; j < i; j++) {
          days[j].levels.highHumidity = '高';
          days[j].evidence.highHumidity += `；连续 ${length} 天湿度 ≥ 80%`;
        }
      }
      runStart = -1;
    }
  }

  const riskFor = (type, key, label, emptyAdvice, unknownAdvice) => {
    const flagged = days
      .filter(day => day.levels[key] !== '无')
      .map(day => ({date: day.date, level: day.levels[key], evidence: day.evidence[key]}));
    const knownLevel = maxLevel(days.map(day => day.levels[key]));
    const level = knownLevel === '无' && flagged.some(day => day.level === '未知') ? '未知' : knownLevel;
    return {
      type,
      label,
      level,
      days: flagged,
      advice: level === '无' ? emptyAdvice : level === '未知' ? unknownAdvice : ADVICE[type]
    };
  };

  const risks = [
    riskFor(
      'drainage',
      'drainage',
      '排水/积水风险',
      '未来七日预报未触发排水风险规则，保持正常排水和浇水节奏。',
      '缺少足够的降水或天气数据，无法判断排水风险，请以实际天气和盆土情况为准。'
    ),
    riskFor(
      'high_humidity',
      'highHumidity',
      '高湿风险',
      '未来七日预报未触发高湿风险规则，保持正常通风和浇水节奏。',
      '缺少足够的湿度数据，无法判断高湿风险，请以实际环境和盆土干湿为准。'
    ),
    riskFor(
      'temperature',
      'temperature',
      '温度风险',
      '未来七日预报未触发温度风险规则，保持正常养护。',
      '缺少足够的气温数据，无法判断温度风险，请以实际天气和植物状态为准。'
    )
  ];

  return {
    city,
    status: 'success',
    period: {start: days[0].date, end: days.at(-1).date, days: days.length},
    source: '天气预报来自 uapis.cn 实时预报接口（与 weather_lookup 同源）；风险等级由本工具按下列固定规则计算。',
    ruleSource: RULE_SOURCE,
    notice: NOTICE,
    isDiseaseProbability: false,
    rules: RULES,
    overallLevel: maxLevel(risks.map(risk => risk.level)),
    risks,
    daily: days.map(day => ({
      date: day.date,
      weather: day.weather,
      tempMax: day.tempMax,
      tempMin: day.tempMin,
      humidity: day.humidity,
      precip: day.precip,
      pop: day.pop,
      levels: day.levels
    }))
  };
}

async function riskAssess(city, signal) {
  if (signal?.aborted) throw new Error('环境风险评估已取消');
  const data = await weather(city, signal);
  const forecast = Array.isArray(data?.forecast) ? data.forecast : [];
  const valid = forecast.filter(day => day && typeof day === 'object' && typeof day.date === 'string');
  if (!valid.length) {
    throw new Error('天气预报数据暂时不可用，无法评估未来七日环境风险，请稍后重试');
  }
  return assessForecast(city, valid);
}

export async function environment(name, args, signal) {
  if (name === 'weather_lookup') {
    const city = cityFrom(args);
    return weather(city, signal);
  }
  if (name === 'weather_history') {
    const city = cityFrom(args);
    return weatherHistory(city, signal);
  }
  if (name === 'risk_assess') {
    const city = cityFrom(args);
    return riskAssess(city, signal);
  }
  throw new Error('不支持的环境工具');
}
