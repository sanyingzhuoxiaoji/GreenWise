// GreenWise 植物养护与番茄病害知识库。
// 每条均来自公开的农业主管部门、大学农技推广或科研科普资料，url 为原文链接。
// 内容为中文摘要与整理，不替代当地植保部门诊断和农药标签。

export const LABEL_NAMES = {
  bacterial_spot: '细菌性斑点病',
  early_blight: '早疫病',
  late_blight: '晚疫病',
  leaf_mold: '叶霉病',
  septoria: '斑枯病',
  mites: '叶螨（红蜘蛛）',
  target_spot: '靶斑病',
  yellow_curl: '黄化曲叶病毒病',
  mosaic: '花叶病毒病',
  healthy: '健康/无病'
};

const BJ = '北京市农业农村局';
const HZ = '杭州市农业农村局';
const BAAFS = '北京市农林科学院植物保护研究所';
const UF = 'University of Florida IFAS Extension';
const MOA = '农业农村部/全国农业技术推广服务中心';
const HN = '湖南省林业局';
const SH = '上海市农业农村委员会';
const NMG = '内蒙古自治区农牧厅';
const CAS = '中国科学院植物研究所';
const CQ = '重庆市风景园林学会';
const WN = '渭南市农业农村局';
const KP = '科普中国';
const BJY = '北京市园林绿化局';
const HH = '怀化市林业局';

export const entries = [
  // ---------------- 番茄十类状态/病害 ----------------
  {
    id: 'bacterial_spot',
    title: '番茄细菌性斑点病（细菌性斑疹病）',
    text: '由细菌引起，苗期和成株期均可发病。叶片初为水渍状小点，后扩大成深褐色不规则斑点，无同心轮纹，四周有黄色晕圈；湿度大时病斑后期可见菌脓。幼果染病初现稍隆起的小斑点，成熟时病斑周围组织仍可较长时间保持绿色；茎和萼片也可出现黑褐色斑点。发生适温约24～30℃，连续风雨天气借雨水飞溅传播，带菌种子和田间病残体也可成为初侵染源。防治以选用健康种子种苗、轮作、清除病残体、避免喷灌传播和叶面长时间湿润为基础，发病初期可选登记细菌性药剂（如春雷素·多粘菌、春雷·噻唑锌等，按标签使用）。',
    url: 'https://agri.hangzhou.gov.cn/art/2025/2/27/art_1229708940_58930589.html',
    source: HZ,
    refs: ['https://kmweb.moa.gov.tw/redirect_files.php?id=10788', 'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/543453437/index.html'],
    labels: ['bacterial_spot'],
    plants: ['番茄'],
    category: 'disease'
  },
  {
    id: 'early_blight',
    title: '番茄早疫病（轮纹病）',
    text: '主要危害叶片、花、茎和果实，典型特征是病斑黑色或褐色、有同心轮纹、边缘具黄色晕圈。叶片初为针尖大小黑点，后成圆形或不规则褐色病斑，潮湿时病斑上长出黑色霉层；茎部多在分杈处出现深褐色椭圆斑，表面有灰黑色霉状物；青果多在花萼附近出现褐色或黑色凹陷斑，后期果实开裂、病部较硬。多从下部叶片开始向上蔓延。温度偏高、湿度偏大有利发病，病菌借气流、雨水传播。防治：与非茄科作物轮作，高垄栽培、合理施肥、加强通风透光，定期摘除下部病叶并集中销毁；发病初期选用登记药剂（如多抗霉素、异菌脲、苯醚甲环唑、代森锰锌等，按标签轮换使用）。',
    url: 'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436237947/index.html',
    source: BJ,
    refs: ['https://agri.hangzhou.gov.cn/art/2025/2/27/art_1229708940_58930589.html'],
    labels: ['early_blight'],
    plants: ['番茄'],
    category: 'disease'
  },
  {
    id: 'late_blight',
    title: '番茄晚疫病（低温高湿、叶背白霉）',
    text: '低温高湿条件下的流行性病害，可侵染叶、茎和果实。叶片多从叶尖或叶缘开始，初为暗绿色水渍状不规则病斑，后转为褐色；高湿时叶背病健交界处长出白色霉层，病叶可迅速腐烂。茎秆出现长条状暗褐色凹陷斑，病部变黑褐色、组织变软甚至腐烂，病部以上可萎蔫倒伏。青果病斑初呈油渍状暗绿色，后为暗褐色云纹状、稍凹陷，果实一般不变软，湿度大时可生少量白霉。适温18～26℃、相对湿度85%以上、降雨或结露时易流行，田间先出现中心病株并迅速蔓延。防治：降湿保温、滴灌或膜下暗灌、避免阴雨天浇水，发现中心病株及时清除病部并带出田外，发病初期按标签选用烯酰吗啉、霜脲·锰锌等登记药剂，并在病株周围重点封锁。',
    url: 'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436229605/index.html',
    source: BJ,
    refs: ['https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436302001/index.html'],
    labels: ['late_blight'],
    plants: ['番茄'],
    category: 'disease'
  },
  {
    id: 'leaf_mold',
    title: '番茄叶霉病（黑霉病）',
    text: '主要为害叶片，通常下部叶片先发病，逐渐向上蔓延。发病初期叶片正面出现浅黄色褪绿斑，叶背面灰白色，随后霉层变为灰褐至黑褐色；湿度大时叶片表面病斑也可长出黑霉。严重时霉层布满叶背，叶片卷曲，整株呈黄褐色干枯。病菌发育适温20～25℃，相对湿度80%以上有利病斑扩展，通风不良、种植过密、多雨高湿易发。防治：选用抗病品种；采用滴灌或膜下暗灌，合理放风，降低棚内湿度和叶面结露时间；及时整枝打杈、摘除老叶，加强通风透光；发病初期按标签选用氟硅唑、苯醚甲环唑等登记药剂。',
    url: 'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436237943/index.html',
    source: BJ,
    refs: ['https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/543423545/index.html'],
    labels: ['leaf_mold'],
    plants: ['番茄'],
    category: 'disease'
  },
  {
    id: 'septoria',
    title: '番茄斑枯病（鱼目斑病、白星病）',
    text: '初发病时叶片背面出现水浸状小圆斑，不久正反面均出现圆形或近圆形病斑，边缘深褐色，中央灰白色、凹陷，直径一般2～3毫米，密生黑色小粒点；严重时叶片枯黄、早衰并早期落叶。茎上病斑椭圆形、褐色，果实上病斑褐色圆形。病菌随病残体在土中越冬，借雨水溅到叶片上，因此接近地面的下部老叶先发病；雨后或露水未干时农事操作也能传播。气温15℃以上遇阴雨天气易流行，初夏发生、采收中后期蔓延快。防治：采收后彻底清除病株残体和杂草，施用充分腐熟有机肥；及时打掉下部病叶、老叶并带出田外销毁；发病初期按标签选用多抗霉素、异菌脲、苯醚甲环唑或代森锰锌等登记药剂。',
    url: 'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436225712/index.html',
    source: BJ,
    labels: ['septoria'],
    plants: ['番茄'],
    category: 'disease'
  },
  {
    id: 'mites',
    title: '番茄叶螨（红蜘蛛、二斑叶螨）',
    text: '叶螨属于蛛形纲，二斑叶螨又名白蜘蛛，成螨体长约0.45～0.55毫米，体色可为橙黄、褐绿等。喜在叶片背面取食，爬行迅速，有趋嫩性和结网习性；螨量大时在叶缘或叶面拉网。受害叶片初期出现许多细小失绿斑点，随后失绿变褐、变硬变脆，最后枯黄脱落。干旱少雨、气温高时危害严重，保护地春秋季常发生。防治：清除残株杂草、培育无虫苗、加强监测，发现叶背失绿斑点时翻看叶背并借助放大镜观察；点片发生时摘除受害叶，释放智利小植绥螨等捕食螨；化学防治需轮换作用机理，避免连续使用同一种杀螨剂，并减少对天敌的广谱杀虫剂。',
    url: 'https://www.baafs.net.cn/ipp/kjsf/kpkt/349a1c4fd6e547709ea23a4250015064.htm',
    source: BAAFS,
    refs: ['https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/543453437/index.html'],
    labels: ['mites'],
    plants: ['番茄'],
    category: 'disease'
  },
  {
    id: 'target_spot',
    title: '番茄靶斑病（棒孢叶斑病）',
    text: '由棒孢菌 Corynespora cassiicola 引起。叶片初生深褐色针尖小斑，早期很像细菌性斑点病；扩大后中央变为浅褐色至灰色，具深色同心轮纹，外围常有弥散状黄色晕圈，容易与早疫病混淆。病斑可迅速连片，造成叶枯和提前落叶；叶柄和茎上病斑多为深褐色椭圆形；果实初为褐色凹陷小斑，扩大后形成深坑，严重时果面出现“X”形或星状开裂。高温高湿有利发病，28～32℃、持续叶面湿润（约16～44小时）是侵染关键，植株内膛郁闭时先从内部叶片发病。防治：与非茄科作物轮作、使用无病壮苗、清除杂草和病残体，改善通风透光，发病初期按当地指导选用登记杀菌剂并轮换作用机理。',
    url: 'https://ask.ifas.ufl.edu/publication/PP351/pdf',
    source: UF,
    labels: ['target_spot'],
    plants: ['番茄'],
    category: 'disease'
  },
  {
    id: 'yellow_curl',
    title: '番茄黄化曲叶病毒病',
    text: '毁灭性病毒病，主要由烟粉虱传播，也可通过带毒种苗远距离传播，夏秋季节发病较重。初期生长迟缓或停滞，植株明显矮化、节间变短；上部新叶边缘出现黄绿不均斑块，叶片黄化、明显变小变厚、向上卷曲，叶质脆硬。后期开花坐果减少，果实变小、膨大慢，成熟期不能正常转色、成熟不均匀。防治核心是“防虫治病”：优先选用抗病品种，培育和使用无毒苗；用50～60目防虫网隔离烟粉虱，通风口同样覆盖；棚内设黄板诱杀（约15～20块/亩）；及时拔除病株、清除棚室周边杂草等寄主；换茬时高温闷棚；发现烟粉虱时按标签选用登记药剂，并轮换用药。',
    url: 'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436225706/index.html',
    source: BJ,
    refs: ['https://www.moa.gov.cn/gk/nszd_1/2014nszd/201403/t20140325_3828234.htm'],
    labels: ['yellow_curl'],
    plants: ['番茄'],
    category: 'disease'
  },
  {
    id: 'mosaic',
    title: '番茄花叶病毒病（及蕨叶、条斑型）',
    text: '花叶型最普遍：叶片出现黄绿相间或深浅相间的斑驳，叶脉透明，叶片略有皱缩，植株略矮，新叶小，果实表面呈花脸状。蕨叶型表现为上部叶片变线状、中下部叶片向上卷曲变厚变硬，植株矮化；条斑型在叶、茎、果上出现茶褐色斑或黑褐色条形斑块。病毒主要通过汁液接触传播，定植、整枝、打杈、绑蔓等农事操作可把病株毒源传给健株，蚜虫迁飞也是重要传毒途径；高温、偏施氮肥、排水不良有利发病。防治：选用抗病品种；种子可用10%磷酸三钠溶液浸泡30分钟后清水冲净；及时拔除病株并销毁；整枝时先健株后病株，手和工具消毒；防治蚜虫；发病初期按标签选用宁南霉素等登记药剂。',
    url: 'https://nyncj.weinan.gov.cn/nyfw/zyy/1792736864132157441.html',
    source: WN,
    refs: ['https://agri.hangzhou.gov.cn/art/2025/2/27/art_1229708940_58930589.html'],
    labels: ['mosaic'],
    plants: ['番茄'],
    category: 'disease'
  },
  {
    id: 'healthy',
    title: '番茄健康植株的识别与日常观察',
    text: '健康番茄叶片颜色均匀、舒展，叶背干净，无异常斑点、霉层、虫体或蛛网；新叶和生长点直立有光泽，开花坐果正常，果实转色均匀。下部最老叶片随生长自然发黄脱落，若没有扩展病斑、霉层或虫害，多为正常老化或环境波动，不必急于喷药。但若黄化从新叶开始、伴随卷曲皱缩，或叶背出现霉层、细小黑点、螨虫，则需进一步排查病害。日常观察重点：早晚看叶片是否萎蔫，翻看下部叶和叶背，检查生长点与花器；记录浇水、温度、施肥和症状变化；无病时以通风、均衡水肥、避免叶面长期湿润为主，不盲目用药。',
    url: 'https://www.kepuchina.cn/xc/201712/t20171218_309779.shtml',
    source: KP,
    refs: ['https://ny.zibo.gov.cn/art/2022/8/24/art_980_2327495.html'],
    labels: ['healthy'],
    plants: ['番茄'],
    category: 'disease'
  },

  // ---------------- 番茄基础养护 ----------------
  {
    id: 'tomato_care_environment',
    title: '番茄基础养护：温度、光照与浇水',
    text: '番茄喜温喜光。棚室栽培缓苗期白天25～30℃；缓苗后白天约25℃、夜间约15℃；结果期白天25～30℃、夜间13～15℃。光照要充足，采用透光好的棚膜并及时除尘，连阴天也要尽量见光，久阴乍晴时缓慢增加见光，防止闪苗。浇水：定植时浇足定植水；第一穗果坐住后结合浇水追肥；之后视墒情约15～20天浇一次，土壤持水量保持约75%，避免忽干忽湿。家庭盆栽应选有排水孔的花盆和疏松介质，结果期保持水分相对稳定，优先早晨从根部浇水，避免打湿叶面，倒掉托盘积水；阴雨天和低温期减少浇水。',
    url: 'https://ny.zibo.gov.cn/art/2022/8/24/art_980_2327495.html',
    source: '淄博市农业农村局',
    labels: ['healthy'],
    plants: ['番茄'],
    category: 'care'
  },
  {
    id: 'tomato_pruning_pollination',
    title: '番茄整枝打杈、摘叶与授粉',
    text: '株高约30厘米时及时插架或吊蔓，单干整枝，一般留6～8穗果。侧枝长至3厘米左右时打杈，植株长旺后侧枝1～2厘米即可摘除；选择晴天操作，先处理健康株，再处理弱株，病株要彻底拔除。及时摘除老叶、黄叶、病叶和过密叶，摘下的叶片集中深埋或销毁；一穗果采完后，其下部叶片可全部摘除。果穗长足后，在果穗前留2片叶打顶。授粉可在每天9～14时用授粉器振动花序，或每亩放置60～80只熊蜂；每穗花过多时摘除畸形花和特小花，一般每穗保留4～5朵，坐果过多时尽早疏果。',
    url: 'https://ny.zibo.gov.cn/art/2022/8/24/art_980_2327495.html',
    source: '淄博市农业农村局',
    labels: ['healthy'],
    plants: ['番茄'],
    category: 'care'
  },
  {
    id: 'tomato_physiological_disorders',
    title: '番茄生理性黄叶、脐腐与缺素排查',
    text: '番茄生理性病害由温度、水分、养分、光照等环境偏差引起，常与病理性病害混发。缺钙、缺硼易引起脐腐病：幼果脐部初为水浸状暗褐色斑点，后扩大为下陷、革质、褐色或黑色坏死区，病果提早变红；预防靠均衡施肥、保持土壤水分稳定、避免忽干忽湿，结果期高温干旱及时浇水、雨季排水。缺钾时叶脉仍绿，脉间褪绿、叶片卷曲，严重时叶缘灼伤，症状先出现在老叶；缺铁时新叶褪绿但叶脉（包括小分枝）仍绿；缺镁多从下部叶片开始，脉间黄化至黄褐。发现上述模式时先查水分、根系和施肥，不要当作传染性病害盲目喷药。',
    url: 'https://www.kepuchina.cn/xc/201712/t20171218_309779.shtml',
    source: KP,
    labels: ['healthy'],
    plants: ['番茄'],
    category: 'care'
  },

  // ---------------- 易混淆鉴别 ----------------
  {
    id: 'confuse_leaf_spots',
    title: '四种番茄叶斑怎么分：早疫、靶斑、斑枯、细菌性斑点',
    text: '早疫病：病斑较大，褐色至黑色，有同心轮纹，边缘黄色晕圈，潮湿时生黑色霉层，多从下部叶开始。靶斑病：初为深褐色针尖小斑，扩大后中央浅褐至灰色、有深色同心轮纹，外围黄色晕圈弥散，病斑易连片，果实可凹陷并星状开裂，高温高湿和内膛郁闭时重。斑枯病：病斑小而圆，直径约2～3毫米，边缘深褐、中央灰白凹陷，密生黑色小粒点（分生孢子器），下部老叶先发。细菌性斑点病：初为水浸状小点，后为深褐色不规则斑，无同心轮纹，有黄色晕圈，湿度大时可见菌脓，果实上形成稍隆起的小斑点。拿不准时先看叶背、病斑大小、轮纹与小黑点，并记录扩展速度。',
    url: 'https://agri.hangzhou.gov.cn/art/2025/2/27/art_1229708940_58930589.html',
    source: '综合：杭州市农业农村局、北京市农业农村局、UF/IFAS',
    refs: [
      'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436237947/index.html',
      'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436225712/index.html',
      'https://ask.ifas.ufl.edu/publication/PP351/pdf'
    ],
    labels: ['early_blight', 'target_spot', 'septoria', 'bacterial_spot'],
    plants: ['番茄'],
    category: 'confusion'
  },
  {
    id: 'confuse_early_late',
    title: '早疫病与晚疫病的区别',
    text: '早疫病偏“温暖高湿”：病斑褐色至黑色、同心轮纹明显、边缘有黄色晕圈，潮湿时生黑色霉层，多从下部叶片向上蔓延，果实病斑较硬、后期开裂。晚疫病偏“低温高湿”：病斑初为暗绿色水渍状、不规则，扩展快，高湿时叶背病健交界处长出白色霉层，茎上为暗褐色凹陷条斑，青果呈油渍状暗绿后转暗褐云纹状、一般不变软；田间常先出现中心病株并迅速蔓延。两者用药方向不同：晚疫病常用烯酰吗啉、霜脲·锰锌等；早疫病常用多抗霉素、异菌脲、苯醚甲环唑等。先看温度条件和病斑是否有轮纹、白霉，再决定措施。',
    url: 'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436229605/index.html',
    source: '综合：北京市农业农村局',
    refs: ['https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436237947/index.html'],
    labels: ['late_blight', 'early_blight'],
    plants: ['番茄'],
    category: 'confusion'
  },
  {
    id: 'confuse_virus_curl',
    title: '黄化曲叶、花叶病毒与螨害/生理卷叶的区别',
    text: '黄化曲叶病毒病：上部新叶黄化、变小变厚、向上卷曲、叶质脆硬，植株矮化、节间短，由烟粉虱传播，夏秋较重。花叶病毒病：叶片黄绿相间斑驳、叶脉透明、皱缩，可伴蕨叶或条斑，主要通过汁液接触和蚜虫传播。叶螨：叶片正面出现细小失绿斑点，后变褐变脆，翻看叶背可见微小螨体或蛛网，干旱高温时重，不会出现黄绿相间斑驳。生理性卷叶或黄叶：常与高温、干旱、强光、缺素或浇水不均有关，没有病斑、霉层、虫体，调整环境后新叶逐渐恢复。病毒病以预防为主，重点在抗病品种、防虫网、治虫和拔除病株；螨害则针对叶背施药或释放捕食螨。',
    url: 'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436225706/index.html',
    source: '综合：北京市农业农村局、渭南市农业农村局、北京市农林科学院',
    refs: [
      'https://nyncj.weinan.gov.cn/nyfw/zyy/1792736864132157441.html',
      'https://www.baafs.net.cn/ipp/kjsf/kpkt/349a1c4fd6e547709ea23a4250015064.htm'
    ],
    labels: ['yellow_curl', 'mosaic', 'mites'],
    plants: ['番茄'],
    category: 'confusion'
  },
  {
    id: 'confuse_leafmold_graymold',
    title: '叶霉病与灰霉病的区别',
    text: '叶霉病主要为害叶片：正面先出现浅黄色褪绿斑，叶背长出灰白至灰褐、黑褐色绒状霉层，下部叶先发，20～25℃、相对湿度80%以上和通风不良时重。灰霉病主要为害果实，也为害花、叶、茎：典型特征是在发病部位产生大量鼠灰色霉层；叶片多从叶尖、残存花瓣或果柄开始，呈“V”字形向内扩展；青果从脐部或蒂部开始呈灰白色软腐并密生灰霉；属低温高湿病害，适宜20～23℃、相对湿度80%以上、弱光，冬春连阴雨和放风不及时易发。叶霉看叶背霉层颜色，灰霉看果实软腐和鼠灰霉层；两者都需降湿、通风、清除病残体并按标签用药。',
    url: 'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436237943/index.html',
    source: '综合：北京市农业农村局',
    refs: ['https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436217254/index.html'],
    labels: ['leaf_mold'],
    plants: ['番茄'],
    category: 'confusion'
  },

  // ---------------- 预防 ----------------
  {
    id: 'prevent_integrated',
    title: '番茄病虫害综合预防：农业、物理与生物措施',
    text: '贯彻“预防为主，综合防治”。农业措施：选用抗（耐）病品种，培育无病虫壮苗；与非茄科作物轮作，清除病残体和杂草；高垄栽培、合理密植、滴灌或膜下暗灌，及时通风降湿，避免阴雨天浇水和整枝。物理措施：棚室出入口和通风口覆盖防虫网，潜叶蛾、粉虱、斑潜蝇、蓟马用40～60目，蝶蛾类用20～30目；用黄板诱杀蚜虫、粉虱、斑潜蝇，蓝板诱杀蓟马，色板高于生长点10～20厘米。生物措施：害虫低密度时释放丽蚜小蜂、烟盲蝽、东亚小花蝽、捕食螨、赤眼蜂等天敌；优先选用生物农药和高效低毒低残留登记药剂，不同作用机理交替轮换。',
    url: 'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/543423545/index.html',
    source: BJ,
    labels: ['late_blight', 'early_blight', 'leaf_mold', 'septoria', 'bacterial_spot', 'target_spot', 'mites', 'yellow_curl', 'mosaic'],
    plants: ['番茄'],
    category: 'prevention'
  },
  {
    id: 'prevent_home_balcony',
    title: '家庭阳台番茄的预防要点',
    text: '家庭种植同样以预防为主。选有排水孔的花盆和疏松介质，保证每天充足光照和通风；浇水从根部浇，早晨进行，避免叶面长时间挂水，阴雨天减少浇水。植株过密时及时打杈、摘除下部老叶和病叶，摘下的病叶装袋丢弃，不要留在盆面或堆肥。新买的苗先单独放置观察几天，确认无虫无斑再与其他植物放在一起。每周翻看下部叶片背面和生长点，检查是否有霉层、小黑点、螨虫或粉虱；可挂黄色粘虫板监测。发现少量病叶及时摘除并记录位置，连续几天观察是否扩展；不盲目加大农药浓度，家庭用药尤其要看清登记范围和安全间隔期。',
    url: 'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/543423545/index.html',
    source: '综合：北京市农业农村局、淄博市农业农村局',
    refs: ['https://ny.zibo.gov.cn/art/2022/8/24/art_980_2327495.html'],
    labels: ['healthy', 'early_blight', 'late_blight', 'leaf_mold', 'septoria', 'bacterial_spot', 'target_spot', 'mites', 'yellow_curl', 'mosaic'],
    plants: ['番茄'],
    category: 'prevention'
  },
  {
    id: 'prevent_houseplants',
    title: '绿萝、龟背竹、多肉的共通预防',
    text: '室内观叶植物和多肉的问题多来自光照、通风和浇水不当。按植物习性给光：绿萝和龟背竹喜明亮散射光、忌强光直射；多肉需要充足但柔和的光照，夏季遮阴防灼伤。浇水前先检查盆土：绿萝、龟背竹表层干了再浇透，多肉等盆土干透后再浇，均要倒掉托盘积水，避免长期潮湿烂根。保持通风，避免冷风直吹和紧贴供暖设备；新植物隔离观察，定期检查叶背和叶心有无虫、霉斑或腐烂。修剪病叶后清洁工具，汁液不要接触眼睛和伤口。发现烂根征兆时先停水、移至阴凉通风处，不要施肥，待恢复后再逐步恢复浇水。',
    url: 'https://nyncw.sh.gov.cn/bwbdzzl/20190128/0009-113588.html',
    source: '综合：上海市农业农村委员会、湖南省林业局、中国科学院植物研究所',
    refs: [
      'http://lyj.hunan.gov.cn/lyj/tslm_71206/lykp/syjs/201512/t20151227_2610408.html',
      'http://www.ibcas.ac.cn/2019gb/kepu/yuandi/200602/t20060205_7303.html'
    ],
    labels: ['healthy'],
    plants: ['绿萝', '多肉', '龟背竹'],
    category: 'prevention'
  },

  // ---------------- 气象风险 ----------------
  {
    id: 'weather_cold_humid',
    title: '寒潮、低温高湿：重点防晚疫病和灰霉病',
    text: '强降温和大风天气下，设施内易形成低温高湿小气候，极易引发番茄晚疫病；冬季低温、高湿、寡照也易造成灰霉病。北京市植物保护站提示：寒潮来临前加固棚室、做好保温防风，出入口挂棉被，棚内可用无滴膜加挂二道幕；大风降温天缓慢揭保温被，多次短时放风，避免长时间高湿。采用滴灌或膜下暗灌，发病后适当控水，阴雨天尽量不浇水、不打杈。增加田间调查频次，发现中心病株及时清除病部并带出棚外深埋。降温前后可叶面喷施免疫诱抗剂提高抗逆性；用药按标签，严格执行安全间隔期。',
    url: 'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436302001/index.html',
    source: BJ,
    refs: ['https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/543453437/index.html'],
    labels: ['late_blight', 'leaf_mold', 'healthy'],
    plants: ['番茄'],
    category: 'weather'
  },
  {
    id: 'weather_warm_humid',
    title: '温暖高湿、连阴雨：叶霉、早疫、斑枯、细菌性斑点与靶斑风险',
    text: '20～25℃且相对湿度80%以上有利叶霉病；气温15℃以上遇连阴雨易发斑枯病；温暖潮湿（18～28℃、高湿或有水膜）有利细菌性斑点病；温度偏高、湿度偏大有利早疫病；28～32℃、持续叶面湿润且植株内膛郁闭时靶斑病风险高。应对：在温度允许时及时放风除湿，避免棚内长时间高湿；采用滴灌、膜下暗灌；连阴天尽量不进行掐须、打杈等农事操作，避免在连阴天气下浇水；及时去除老叶、病叶、病果并在棚外无害化处理；雨前雨后加强检查下部叶片和叶背，按病害种类选择登记药剂并轮换。',
    url: 'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/543453437/index.html',
    source: '综合：北京市农业农村局、UF/IFAS',
    refs: [
      'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436237943/index.html',
      'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436225712/index.html',
      'https://ask.ifas.ufl.edu/publication/PP351/pdf'
    ],
    labels: ['leaf_mold', 'early_blight', 'septoria', 'bacterial_spot', 'target_spot'],
    plants: ['番茄'],
    category: 'weather'
  },
  {
    id: 'weather_hot_dry',
    title: '高温干旱：叶螨与黄化曲叶病毒病风险上升',
    text: '二斑叶螨等叶螨在干旱少雨、气温高时危害严重，露地以6～7月为盛期，保护地春秋季严重；高温干燥还会加剧植株水分胁迫。黄化曲叶病毒病由烟粉虱传播，夏秋季节发病较重，高温干旱条件下烟粉虱活动频繁。应对：高温时段合理遮阳、通风降温，保持土壤水分相对稳定但不要大水漫灌；经常翻看叶片背面，发现细小失绿斑点、螨体或蛛网及时处理；棚室通风口覆盖50～60目防虫网，悬挂黄板监测烟粉虱；避免在高温时段喷药，优先保护天敌，必要时按标签轮换用药。',
    url: 'https://www.baafs.net.cn/ipp/kjsf/kpkt/349a1c4fd6e547709ea23a4250015064.htm',
    source: '综合：北京市农林科学院植物保护研究所、北京市农业农村局',
    refs: ['https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436225706/index.html'],
    labels: ['mites', 'yellow_curl'],
    plants: ['番茄'],
    category: 'weather'
  },
  {
    id: 'weather_rain',
    title: '降雨与浇水：斑枯、细菌性斑点、晚疫的传播风险',
    text: '雨水是多种番茄病害的传播条件：斑枯病菌可借雨水溅到叶片上，所以近地面的下部叶片先发病；细菌性斑点病通过雨水、露水或灌溉水传播；晚疫病在降雨早、雨日多、雨量大、持续时间长时易发生和流行，浇水过多或浇后遇阴雨天也会加重。应对：露地注意排水，棚室采用滴灌或膜下暗灌，避免大水漫灌和傍晚浇水；雨后或露水未干时不整枝打杈，减少人为传播；及时摘除病叶、病果并带出田外；雨后重点检查下部老叶、叶背和茎基部，发现中心病株及时处理；根据天气和病害种类按标签用药。',
    url: 'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436225712/index.html',
    source: '综合：北京市农业农村局、杭州市农业农村局',
    refs: [
      'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436229605/index.html',
      'https://agri.hangzhou.gov.cn/art/2025/2/27/art_1229708940_58930589.html'
    ],
    labels: ['septoria', 'bacterial_spot', 'late_blight'],
    plants: ['番茄'],
    category: 'weather'
  },

  // ---------------- 安全 ----------------
  {
    id: 'safety_pesticide_use',
    title: '农药安全使用：诊断、选购、配制与防护',
    text: '先准确识别病虫害，再选择对症的登记药剂；到有农药经营许可证的正规店购买，查看农药登记证、生产许可证、产品标准“三证”和登记范围，不买标签模糊或过期的农药。严格按标签剂量和使用次数，不随意加大浓度或混配；配药远离住宅、牲畜栏和水源，采用“二次法”稀释，不用瓶盖量药，不用手直接搅拌。施药人员应穿戴手套、口罩、防护服等，施药期间不进食、饮水、吸烟；雨前、3级以上大风和高温天气不施药，站在上风口。施药田块做好警示标记，药械和包装废弃物妥善处理；出现头晕、恶心等中毒症状立即停止作业、脱去污染衣物并携标签就医。',
    url: 'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436462831/index.html',
    source: BJ,
    labels: ['late_blight', 'early_blight', 'leaf_mold', 'septoria', 'bacterial_spot', 'target_spot', 'mites', 'yellow_curl', 'mosaic'],
    plants: ['番茄'],
    category: 'safety'
  },
  {
    id: 'safety_interval_harvest',
    title: '农药安全间隔期与采收：喷药后几天能摘',
    text: '喷了农药几天能摘番茄？答案看农药标签上的安全间隔期（PHI）。安全间隔期是指最后一次施药到作物采收的最短间隔时间。在这段时间内，农药通过作物生长稀释、生物降解、光照分解、雨水冲刷等逐渐降至最大残留限量以下。安全间隔期因药剂种类、作物、环境、季节、施药次数和方法而异，必须按农药标签规定执行；最后一次施药与最早采收之间的间隔必须大于安全间隔期，安全间隔期内不能采收上市。例如标签标注安全间隔期7天，就应等7天后再采摘；不同农药间隔不同，不能一概而论。蔬菜生产禁止使用国家明令禁止的农药，剧毒、高毒农药不得用于蔬菜、瓜果、茶叶、菌类和中草药材。采摘前查看用药记录和标签，不确定时咨询当地植保部门。',
    url: 'http://www.kepu.gov.cn/jnsc2025/content_353181.html',
    source: '中国科普网（北京市农业农村宣传中心）',
    refs: ['https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436462831/index.html'],
    labels: ['late_blight', 'early_blight', 'leaf_mold', 'septoria', 'bacterial_spot', 'target_spot', 'mites', 'yellow_curl', 'mosaic'],
    plants: ['番茄'],
    category: 'safety'
  },
  {
    id: 'safety_pollinator',
    title: '熊蜂授粉期间的用药安全',
    text: '使用熊蜂授粉时，初花期放入蜂群，一般每亩1箱（约60只）。尽量选用对熊蜂低毒、残效期短的农药，不可使用吡虫啉、噻虫嗪、高效氟氯氰菊酯等对蜂类高风险的药剂。施药时将蜂箱搬出棚室，并等待对蜂群的安全间隔期满后再搬回；放蜂期间避免在蜂箱附近直接喷药。同时注意：低温阴雨天棚内用药优先选择烟剂、粉尘剂等不增加湿度的剂型，并严格按标签剂量和次数使用。家庭阳台种植若没有熊蜂，也应避免在开花期随意喷施广谱杀虫剂，以免影响授粉昆虫。',
    url: 'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/543423545/index.html',
    source: BJ,
    labels: ['healthy'],
    plants: ['番茄'],
    category: 'safety'
  },
  {
    id: 'safety_houseplant_toxicity',
    title: '绿萝、龟背竹的汁液安全与儿童宠物防护',
    text: '绿萝和龟背竹都属于天南星科。龟背竹的汁液、茎和叶含有草酸钙针晶等刺激性物质，误食一小块即可引起口腔、舌头、咽喉和食道疼痛、烧灼感和发炎，并可能出现流涎、呕吐、腹泻、吞咽困难，严重时可致气道阻塞；皮肤或眼睛接触汁液也会受刺激。绿萝汁液同样含草酸钙结晶，毒性较弱，但不应误食或揉入眼睛、伤口。日常修剪、扦插后及时洗手，避免幼儿和宠物啃咬叶片；有小孩或宠物的家庭把植物放在够不到的位置。若误食，及时就医并携带植物样本；汁液入眼用大量清水冲洗。',
    url: 'https://www3.ha.org.hk/toxicplant/hk/monstera_deliciosa.html',
    source: '香港医院管理局有毒植物图鉴、湖南省林业局',
    refs: [
      'http://lyj.hunan.gov.cn/tslm_71206/lykp/syjs/201512/t20151227_2612110.html',
      'http://district.ce.cn/newarea/roll/201212/24/t20121224_23969298_1.shtml'
    ],
    labels: ['healthy'],
    plants: ['绿萝', '龟背竹'],
    category: 'safety'
  },

  // ---------------- 复查 ----------------
  {
    id: 'recheck_disease_3to7days',
    title: '发现病斑后的复查：3～7天看是否扩展',
    text: '发现病叶或病斑后，先摘除病叶、清理病残体并记录日期和位置，对同部位拍照或用标记圈出病斑边界，以便对比。复查重点：病斑是否变大、是否出现新的同心轮纹或霉层，叶背是否长出白霉/黑霉，病斑是否从下部叶向新叶蔓延，茎和果是否有新斑。参考各地植保指导的防治节奏：晚疫病发现中心病株后在周围重点施药，每隔3～5天喷1次、连喷2～3次并观察扩展；叶霉病、斑枯病、早疫病发病初期常按7～10天间隔用药，连续2～3次。若3～5天内病斑明显扩展或出现新发病株，应重新核对诊断并咨询当地植保部门；若不再扩展、病斑干枯，继续通风降湿和清除病残体，不盲目加药。',
    url: 'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436229605/index.html',
    source: '综合：北京市农业农村局',
    refs: [
      'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436237943/index.html',
      'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436225712/index.html',
      'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436237947/index.html'
    ],
    labels: ['late_blight', 'leaf_mold', 'septoria', 'early_blight'],
    plants: ['番茄'],
    category: 'recheck'
  },
  {
    id: 'recheck_after_weather',
    title: '寒潮、连阴雨、降雨后的复查清单',
    text: '天气过程后是病害容易显现的窗口。寒潮或强降温后：检查棚室保温、叶面结露和植株萎蔫情况，重点看叶尖、叶缘是否出现水渍状暗绿斑，叶背是否有白霉，茎基部是否变褐；增加调查频次，发现中心病株及时清除病部。连阴雨后：先看棚内湿度和通风，检查下部老叶是否有圆形灰白斑（斑枯）、水渍状褐斑（细菌性斑点）或褪绿斑背生霉层（叶霉）。降雨后：检查近地面叶片、叶背和果实，注意雨水飞溅传播；不要立即在潮湿植株上整枝。高温干旱后：翻看叶背是否有叶螨、蛛网，检查上部新叶是否黄化卷曲。复查后把症状、日期、处理方式记下来，便于对比下一次变化。',
    url: 'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/543453437/index.html',
    source: '综合：北京市农业农村局',
    refs: [
      'https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/436302001/index.html',
      'https://www.baafs.net.cn/ipp/kjsf/kpkt/349a1c4fd6e547709ea23a4250015064.htm'
    ],
    labels: ['late_blight', 'leaf_mold', 'septoria', 'bacterial_spot', 'mites', 'healthy'],
    plants: ['番茄'],
    category: 'recheck'
  },
  {
    id: 'recheck_care_adjustment',
    title: '家庭养护调整后的复查：看新叶与新根',
    text: '调整浇水、光照或温度后，不要频繁改变措施，给植物一个观察周期。龟背竹因浇水过多或排水不畅出现烂根、叶片下垂失去光泽时，应移到阴处、停止浇水、暂停施肥，仅向叶面喷雾，保持盆土稍干，约10天观察是否恢复生长；若继续腐烂需检查根系。多肉休眠期表现为叶色暗淡、生长停滞、新根少，此时应减少或停止浇水并停止施肥，待春秋生长季新叶、新根出现后再恢复正常水肥。绿萝冬季低于10℃易落叶，调整到温暖、有散射光的位置后观察新叶是否萌发；恢复期间避免突然大量浇水和施肥。复查时记录新叶颜色、叶片硬度、盆土干湿和是否长新根，比只看老叶更可靠。',
    url: 'https://nyncw.sh.gov.cn/bwbdzzl/20190128/0009-113588.html',
    source: '综合：上海市农业农村委员会、湖南省林业局、中国科学院植物研究所、怀化市林业局',
    refs: [
      'http://lyj.hunan.gov.cn/lyj/tslm_71206/lykp/syjs/201512/t20151227_2610408.html',
      'http://www.ibcas.ac.cn/2019gb/kepu/yuandi/200602/t20060205_7303.html',
      'https://www.huaihua.gov.cn/linye/c110015/201705/49143139a698436da2b9e289066d22f6.shtml'
    ],
    labels: ['healthy'],
    plants: ['绿萝', '多肉', '龟背竹'],
    category: 'recheck'
  },

  // ---------------- 绿萝、多肉、龟背竹基础养护 ----------------
  {
    id: 'pothos_care',
    title: '绿萝基础养护：散射光、浇水与温度',
    text: '绿萝是阴性植物，忌阳光直射，喜散射光、较耐阴；室内可放窗旁但避免强光，阳光过强会灼伤叶片，过阴会使叶面斑纹变淡，通常每天约4小时散射光生长较好。土壤以疏松、富含有机质、微酸性至中性沙壤土为佳，可每3年换盆一次。适宜温度白天20～28℃、夜间15～18℃；冬季室温不低于10℃可安全越冬，低于5℃易落叶。浇水以盆土湿润为度，发现盆土变白时浇透；夏季可向气根和叶面喷雾增加湿度，冬季少浇水、保持盆土不干即可。施肥以氮肥为主、钾肥为辅，生长期约每10天施稀薄液肥一次，冬季停止施肥。',
    url: 'http://lyj.hunan.gov.cn/lyj/tslm_71206/lykp/syjs/201512/t20151227_2610408.html',
    source: HN,
    labels: ['healthy'],
    plants: ['绿萝'],
    category: 'care'
  },
  {
    id: 'pothos_winter',
    title: '绿萝冬季养护：防寒、控水与增湿',
    text: '绿萝喜湿热，最佳生长温度20～30℃。冬季应放在室内光照较好的位置，正午可搬到封闭阳台见光，但温度低时尽量少开窗，避免叶片冻伤；室温10℃以上可安全越冬，20℃以上可正常生长。注意避免温差过大，叶片不要靠近供暖设备。冬季浇水不可过勤，水温不宜过凉，最好晾晒一天后再浇；可向棕柱气生根处喷水，减少蒸发过快造成的吸水不足。在保证温度的前提下，可通过加湿器、喷雾、花盆托盘蓄水等方式提高局部湿度。冬季生长缓慢，少施肥，入冬后以叶面喷施专用叶面肥为主。',
    url: 'http://lyj.hunan.gov.cn/tslm_71206/lykp/syjs/201512/t20151227_2596535.html',
    source: HN,
    labels: ['healthy'],
    plants: ['绿萝'],
    category: 'care'
  },
  {
    id: 'succulent_care',
    title: '多肉基础养护：光照、配土与浇水频率',
    text: '多数多肉喜欢凉爽、光照充足的环境，主要生长期在春秋，耐干旱、不耐寒，忌高温潮湿、烈日暴晒和土壤积水。土壤要疏松透气、排水良好，可用泥炭土、珍珠岩、蛭石按约3:2:1混合，花盆选有排水孔的透气材质（如红陶盆、陶瓷盆）。光照每天至少3～4小时，夏季强光需遮阴防灼伤，十二卷属等对光照要求较低可放明亮无直射光处。浇水遵循“见干见湿”，等盆土干透后再浇透；春秋生长旺季约1～2周浇一次，夏季高温休眠期约2～3周一次并选早晚凉爽时浇，冬季低温生长慢可每月一次。建议浸盆或沿盆边慢浇，避免水积在莲座叶心引起腐烂。',
    url: 'http://nmt.nmg.gov.cn/yw/syjs/hh/202601/t20260129_2856023.html',
    source: '综合：内蒙古自治区农牧厅、北京市园林绿化局、中国科学院植物研究所',
    refs: [
      'https://yllhj.beijing.gov.cn/ztxx/bjhx/hhzs/202012/t20201228_2187873.shtml',
      'http://www.ibcas.ac.cn/2019gb/kepu/yuandi/200602/t20060205_7303.html'
    ],
    labels: ['healthy'],
    plants: ['多肉'],
    category: 'care'
  },
  {
    id: 'succulent_dormancy',
    title: '多肉休眠期识别与夏冬管理',
    text: '多肉植物在原产地形成休眠或半休眠习性，不同品种休眠期有的在夏季、有的在冬季。休眠特征：叶片颜色暗淡无光泽、全株叶色趋于一致；新根少、根梢无嫩梢；心叶变宽或平顶、生长停滞，少量落叶或叶尖枯萎。生长期则新叶鲜嫩有光泽、根梢有嫩梢、茎梢渐尖成锐角。休眠期管理：完全休眠不浇水、保持土壤干燥；一般休眠保持土壤潮润；半休眠酌情浇水；不论何种休眠都停止施肥，避免肥害烂根。多数陆生仙人掌类生长适温白天28～35℃、夜间10～15℃；夏季休眠类适宜25～32℃，冬季休眠类适宜2～5℃（少数怕寒品种7～10℃）。春秋复苏后再逐步恢复水肥。',
    url: 'https://www.huaihua.gov.cn/linye/c110015/201705/49143139a698436da2b9e289066d22f6.shtml',
    source: '综合：怀化市林业局、中国科学院植物研究所',
    refs: ['http://www.ibcas.ac.cn/2019gb/kepu/yuandi/200602/t20060205_7303.html'],
    labels: ['healthy'],
    plants: ['多肉'],
    category: 'care'
  },
  {
    id: 'monstera_care',
    title: '龟背竹基础养护：散射光、湿度与浇水',
    text: '龟背竹为天南星科常绿藤本，较耐阴、忌烈日暴晒，喜散射光；阳光过强叶片会灼伤焦枯，光线太暗叶色又会淡化。夏季可放北窗或荫棚下，冬季宜放朝南窗台见光。喜温暖，生长适温约15～25℃（也有资料称30℃左右最适），10℃时生长缓慢，5℃时停止生长进入休眠，冬季室内越冬不宜低于5℃。喜湿润，盆土保持“干而不裂、润而不湿”，空气湿度以60%左右为宜；夏季可向叶面喷雾和淋水，冬季低温时不要向叶面喷水，以免叶面出现黑斑。土壤用园土、河沙、腐叶土等配成疏松排水良好的微酸性土。4～9月生长旺盛期可每半个月施一次稀薄液肥；大株可2～3年翻盆换土一次。',
    url: 'http://www.cqla.cn/chinese/news/news_view.asp?id=65646',
    source: '综合：重庆市风景园林学会、上海市农业农村委员会',
    refs: ['https://nyncw.sh.gov.cn/bwbdzzl/20190128/0009-113588.html'],
    labels: ['healthy'],
    plants: ['龟背竹'],
    category: 'care'
  },
  {
    id: 'monstera_root_rot',
    title: '龟背竹烂根、叶片下垂的判断与处理',
    text: '龟背竹浇水过多或盆土长期排水不畅，会引起根部腐烂，表现为叶片下垂、失去光泽、植株停止生长、叶面凹凸不平。发现后应立即移到阴处，停止浇水，更不要施肥，只用喷壶向叶面每天喷雾多次，让盆土稍带干，约10天观察能否恢复生长；若症状继续加重，需脱盆检查并剪除腐烂根系，换用疏松透气的培养土重新栽种。恢复期间避免强光直射和冷风，待新叶萌发、盆土干湿循环正常后再逐步恢复浇水与稀薄施肥。平时以“润而不湿”为原则，盆底不积水；冬季低温时减少浇水并停止叶面喷水。',
    url: 'https://nyncw.sh.gov.cn/bwbdzzl/20190128/0009-113588.html',
    source: SH,
    labels: ['healthy'],
    plants: ['龟背竹'],
    category: 'care'
  }
];

export default entries;
