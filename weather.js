const WEATHER_URL = 'https://uapis.cn/api/v1/misc/weather';
const TIMEOUT_MS = 10000;

export async function weather(city = '杨浦区', signal) {
  if (typeof city !== 'string') throw new Error('请输入有效的城市或区名');
  city = city.trim();
  if (!city) throw new Error('请输入有效的城市或区名');
  if (city.length > 50) throw new Error('地点名称过长，请精简后重试');
  if (signal?.aborted) throw new Error('天气查询已取消');

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  const cancel = () => controller.abort();
  signal?.addEventListener('abort', cancel, {once: true});
  const abortedError = () =>
    signal?.aborted ? new Error('天气查询已取消') : new Error('天气查询超时，请稍后重试');

  try {
    const url = new URL(WEATHER_URL);
    url.search = new URLSearchParams({
      city,
      extended: 'true',
      forecast: 'true',
      hourly: 'true'
    });

    let resp;
    try {
      resp = await fetch(url, {
        signal: controller.signal,
        headers: {Accept: 'application/json'}
      });
    } catch {
      if (controller.signal.aborted) throw abortedError();
      throw new Error('无法连接天气服务，请检查网络后重试');
    }

    if (!resp.ok) {
      if (resp.status === 404) throw new Error('未找到该地点，请检查城市或区名');
      throw new Error('天气服务暂时不可用，请稍后重试');
    }

    let data;
    try {
      data = await resp.json();
    } catch {
      if (controller.signal.aborted) throw abortedError();
      throw new Error('天气数据解析失败，请稍后重试');
    }

    if (!data || typeof data !== 'object' || Array.isArray(data)) {
      throw new Error('天气数据异常，请稍后重试');
    }
    if (data.error || (!data.weather && data.temperature == null && !data.forecast?.length && !data.hourly_forecast?.length)) {
      if (data.error === 'LOCATION_NOT_FOUND') throw new Error('未找到该地点，请检查城市或区名');
      throw new Error('天气服务暂时不可用，请稍后重试');
    }

    return {
      city,
      status: 'success',
      current: {
        weather: data.weather ?? null,
        temp: data.temperature ?? null,
        humidity: data.humidity ?? null
      },
      forecast: Array.isArray(data.forecast) ? data.forecast : [],
      hourly: Array.isArray(data.hourly_forecast) ? data.hourly_forecast : []
    };
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', cancel);
  }
}
