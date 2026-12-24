import { test, expect } from 'bun:test';
import { Database } from 'bun:sqlite';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { openMemory } from './memory.js';

const tempDb = () => {
  const dir = mkdtempSync(join(tmpdir(), 'gw-history-'));
  return { dir, file: join(dir, 'plants.sqlite') };
};
const turn = (overrides = {}) => ({
  text: '番茄叶子发黄怎么办？',
  photo: null,
  crop: '',
  events: [],
  elapsed: 12,
  status: 'completed',
  ...overrides
});
const memory = (overrides = {}) => ({
  turns: [[
    { role: 'user', content: '番茄叶子发黄怎么办？' },
    { role: 'assistant', content: '先检查土壤干湿。' }
  ]],
  summary: '',
  ...overrides
});

test('同库增表不破坏旧档案，历史关闭重开后恢复且首问生成标题', () => {
  const { dir, file } = tempDb();
  try {
    // 旧版本只有档案表；打开新版后旧数据必须原样保留。
    const legacy = new Database(file);
    legacy.exec(`
      CREATE TABLE plants (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL COLLATE NOCASE UNIQUE,
        species TEXT NOT NULL DEFAULT '',
        location TEXT NOT NULL DEFAULT '',
        notes TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
      );
    `);
    legacy.query('INSERT INTO plants (name, species, location, notes, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)')
      .run('旧番茄', '番茄', '南阳台', '旧备注', '2026-01-01T00:00:00.000Z', '2026-01-01T00:00:00.000Z');
    legacy.close();

    let store = openMemory(file);
    try {
      expect(store.list().map(p => p.name)).toEqual(['旧番茄']);
      const plantId = store.list()[0].id;
      const mem1 = memory();
      const firstTurn = turn({ text: '  番茄叶子   发黄怎么办？ ', crop: 'tomato', elapsed: 42.5, status: 'aborted' });
      const id = store.history.append('p1', plantId, null, firstTurn, mem1);
      expect(typeof id).toBe('string');
      expect(id.length).toBeGreaterThan(0);

      const listed = store.history.list('p1', plantId);
      expect(listed).toHaveLength(1);
      expect(listed[0].id).toBe(id);
      expect(listed[0].title).toBe('番茄叶子 发黄怎么办？');
      expect(typeof listed[0].updatedAt).toBe('string');

      const secondTurn = turn({ text: '第二问', events: [{ type: 'text', text: '先看土壤。' }] });
      const mem2 = memory({ summary: '用户提到叶子发黄。' });
      expect(store.history.append('p1', plantId, id, secondTurn, mem2)).toBe(id);

      // 标题只取首问，后续追加不覆盖。
      expect(store.history.list('p1', plantId)[0].title).toBe('番茄叶子 发黄怎么办？');
      const loaded = store.history.get('p1', plantId, id);
      expect(loaded.turns).toHaveLength(2);
      expect(loaded.turns[0]).toEqual(firstTurn);
      expect(loaded.turns[1]).toEqual(secondTurn);
      expect(loaded.memory).toEqual(mem2);
      expect(store.history.getMemory('p1', plantId, id)).toEqual(mem2);
      expect(Object.keys(store.history.getMemory('p1', plantId, id)).sort()).toEqual(['summary', 'turns']);
    } finally {
      store.close();
    }

    store = openMemory(file);
    try {
      expect(store.list().map(p => p.name)).toEqual(['旧番茄']);
      const plantId = store.list()[0].id;
      const listed = store.history.list('p1', plantId);
      expect(listed).toHaveLength(1);
      expect(listed[0].title).toBe('番茄叶子 发黄怎么办？');
      const loaded = store.history.get('p1', plantId, listed[0].id);
      expect(loaded.turns).toHaveLength(2);
      expect(loaded.turns[0].text).toBe('  番茄叶子   发黄怎么办？ ');
      expect(loaded.turns[0].crop).toBe('tomato');
      expect(loaded.turns[0].elapsed).toBe(42.5);
      expect(loaded.turns[0].status).toBe('aborted');
      expect(loaded.turns[1].events).toEqual([{ type: 'text', text: '先看土壤。' }]);
      expect(loaded.memory.summary).toBe('用户提到叶子发黄。');
    } finally {
      store.close();
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('长首问标题截断，空首问使用默认标题，列表新到旧排序', () => {
  const { dir, file } = tempDb();
  try {
    const store = openMemory(file);
    try {
      const plantId = store.run('plant_profile', { action: 'create', name: '标题植物' }).plant.id;
      const long = store.history.append('p1', plantId, null, turn({ text: '一'.repeat(40) }), memory());
      const empty = store.history.append('p1', plantId, null, turn({ text: '   ' }), memory());
      const list = store.history.list('p1', plantId);
      expect(list.map(x => x.id)).toEqual([empty, long]);
      const longTitle = list.find(x => x.id === long).title;
      expect([...longTitle].length).toBeLessThanOrEqual(30);
      expect(longTitle.endsWith('…')).toBe(true);
      expect(list.find(x => x.id === empty).title).toBe('新对话');

      const before = list.find(x => x.id === long).updatedAt;
      store.history.append('p1', plantId, long, turn({ text: '继续追问' }), memory());
      const reordered = store.history.list('p1', plantId);
      expect(reordered.map(x => x.id)).toEqual([long, empty]);
      expect(Date.parse(reordered[0].updatedAt)).toBeGreaterThan(Date.parse(before));
      expect(reordered[0].title).toBe(longTitle);
    } finally {
      store.close();
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('历史按 provider、plantId（含空档案）隔离，非法 id 追加失败', () => {
  const { dir, file } = tempDb();
  try {
    const store = openMemory(file);
    try {
      const a = store.run('plant_profile', { action: 'create', name: '植物A' }).plant.id;
      const b = store.run('plant_profile', { action: 'create', name: '植物B' }).plant.id;
      const p1a = store.history.append('p1', a, null, turn({ text: 'p1-a' }), memory());
      const p1b = store.history.append('p1', b, null, turn({ text: 'p1-b' }), memory());
      const p2a = store.history.append('p2', a, null, turn({ text: 'p2-a' }), memory());
      const p1none = store.history.append('p1', null, null, turn({ text: 'p1-none' }), memory());

      expect(store.history.list('p1', a).map(x => x.id)).toEqual([p1a]);
      expect(store.history.list('p1', b).map(x => x.id)).toEqual([p1b]);
      expect(store.history.list('p2', a).map(x => x.id)).toEqual([p2a]);
      expect(store.history.list('p1', null).map(x => x.id)).toEqual([p1none]);

      for (const [provider, plantId, id] of [
        ['p2', a, p1a], ['p1', b, p1a], ['p1', a, p1b], ['p1', a, p2a], ['p1', a, p1none], ['p1', null, p1a]
      ]) {
        expect(store.history.get(provider, plantId, id)).toBeNull();
        expect(store.history.getMemory(provider, plantId, id)).toBeNull();
        expect(() => store.history.append(provider, plantId, id, turn({ text: '越权' }), memory())).toThrow();
        expect(store.history.remove(provider, plantId, id)).toBe(false);
      }
      expect(store.history.get('p1', a, p1a)).not.toBeNull();
      expect(store.history.get('p1', null, p1none)).not.toBeNull();
      expect(() => store.history.append('p1', a, 'does-not-exist', turn(), memory())).toThrow();
      expect(() => store.history.append('p1', 999999, null, turn(), memory())).toThrow();
      expect(store.history.get('p1', a, 'does-not-exist')).toBeNull();
      expect(store.history.getMemory('p1', a, 'does-not-exist')).toBeNull();
    } finally {
      store.close();
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('删除会话后不复活，删除档案级联清理会话，空白新对话不删档案', () => {
  const { dir, file } = tempDb();
  try {
    const store = openMemory(file);
    try {
      const a = store.run('plant_profile', { action: 'create', name: '待删植物' }).plant.id;
      const keep = store.history.append('p1', a, null, turn({ text: '保留' }), memory());
      const gone = store.history.append('p1', a, null, turn({ text: '删除' }), memory());
      expect(store.history.remove('p1', a, gone)).toBe(true);
      expect(store.history.get('p1', a, gone)).toBeNull();
      expect(store.history.getMemory('p1', a, gone)).toBeNull();
      expect(store.history.remove('p1', a, gone)).toBe(false);
      expect(() => store.history.append('p1', a, gone, turn({ text: '复活' }), memory())).toThrow();
      expect(store.history.list('p1', a).map(x => x.id)).toEqual([keep]);

      const blank = store.history.append('p1', null, null, turn({ text: '空白对话' }), memory());
      expect(store.list().map(p => p.id)).toContain(a);

      store.run('plant_profile', { action: 'delete', plantId: a });
      expect(store.history.list('p1', a)).toEqual([]);
      expect(store.history.get('p1', a, keep)).toBeNull();
      expect(store.history.getMemory('p1', a, keep)).toBeNull();
      expect(store.history.get('p1', null, blank)).not.toBeNull();
    } finally {
      store.close();
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('图片引用只来自真实字段，忽略文本/参数/记忆路径，删除后随会话消失', () => {
  const { dir, file } = tempDb();
  try {
    const store = openMemory(file);
    try {
      const plant = store.run('plant_profile', { action: 'create', name: '图片植物' }).plant.id;
      const toolString = JSON.stringify({
        ok: true,
        heatmap: '/images/tool-heat.jpg',
        matches: [{ label: 'healthy', score: 0.8, image: '/images/tool-case.jpg' }],
        note: '/images/fake-note.jpg',
        text: '/images/fake-result-text.jpg',
        escape: '/images/../escape.jpg',
        bad: '/images/not-allowed.png'
      });
      const conv = store.history.append('p1', plant, null, turn({
        text: '看看 /images/fake-user-text.jpg 这张',
        photo: '/images/user-photo.jpg',
        events: [
          { type: 'plan', text: '/images/fake-plan.jpg' },
          { type: 'text', text: '普通回答 /images/fake-text.jpg' },
          { type: 'calling', id: 'c1', name: 'diagnose', label: '初筛', args: { path: '/images/fake-args.jpg' } },
          { type: 'tool', id: 'c1', name: 'diagnose', result: toolString, elapsed: 5, isError: false },
          { type: 'tool', id: 'c2', name: 'similar', result: { matches: [{ image: '/images/tool-case2.jpg' }] }, elapsed: 3, isError: false },
          { type: 'confirm', id: 'k1', label: '保存', args: { photo: '/images/fake-confirm.jpg' }, allow: true },
          { type: 'unknown', text: '忽略' }
        ]
      }), memory({
        turns: [[
          { role: 'user', content: '/images/fake-memory-user.jpg' },
          { role: 'tool', content: JSON.stringify({ heatmap: '/images/memory-heat.jpg', note: '/images/fake-memory-note.jpg' }) },
          { role: 'assistant', content: JSON.stringify({ image: '/images/fake-memory-assistant.jpg' }) }
        ]],
        summary: '摘要 /images/fake-summary.jpg'
      }));

      const loaded = store.history.get('p1', plant, conv);
      expect(loaded.turns[0].events.map(e => e.type)).toEqual(['plan', 'text', 'calling', 'tool', 'tool', 'confirm']);
      expect(loaded.turns[0].events.find(e => e.type === 'confirm').allow).toBe(true);

      const names = new Set(store.history.imageNames());
      for (const name of [
        'user-photo.jpg', 'tool-heat.jpg', 'tool-case.jpg', 'tool-case2.jpg'
      ]) expect(names.has(name)).toBe(true);
      // 文本/参数里的路径、记忆快照（模型截断版）和非法文件名都不作为图片引用。
      for (const name of [
        'fake-user-text.jpg', 'fake-plan.jpg', 'fake-text.jpg', 'fake-args.jpg',
        'fake-note.jpg', 'fake-result-text.jpg', 'fake-confirm.jpg', 'fake-memory-user.jpg',
        'fake-memory-note.jpg', 'fake-memory-assistant.jpg', 'fake-summary.jpg',
        'memory-heat.jpg', 'escape.jpg', 'not-allowed.png'
      ]) expect(names.has(name)).toBe(false);

      store.history.remove('p1', plant, conv);
      expect([...store.history.imageNames()]).toEqual([]);

      store.run('plant_profile', { action: 'delete', plantId: plant });
      expect([...store.history.imageNames()]).toEqual([]);
    } finally {
      store.close();
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('入库不保留原始图片编码与 reasoning，confirm 的 allow 始终为布尔值', () => {
  const { dir, file } = tempDb();
  try {
    const store = openMemory(file);
    try {
      const plant = store.run('plant_profile', { action: 'create', name: '脱敏植物' }).plant.id;
      const dataUrl = 'data:image/jpeg;base64,AAAA';
      const id = store.history.append('p1', plant, null, turn({
        text: `看看 ${dataUrl}`,
        photo: dataUrl,
        reasoning: '不应保存的推理',
        events: [
          { type: 'text', text: `图 ${dataUrl}`, reasoning: '思考' },
          { type: 'confirm', id: 'k', label: '保存', args: {}, allow: 'yes' }
        ]
      }), memory({ summary: `摘要 ${dataUrl}`, reasoning: '思考' }));

      const loaded = store.history.get('p1', plant, id);
      expect(loaded.turns[0].photo).toBeNull();
      expect(loaded.turns[0].text).toContain('[图片]');
      expect(loaded.turns[0].text).not.toContain('base64');
      expect(loaded.turns[0]).not.toHaveProperty('reasoning');
      expect(loaded.turns[0].events[0].text).not.toContain('base64');
      expect(loaded.turns[0].events[0]).not.toHaveProperty('reasoning');
      expect(loaded.turns[0].events[1].allow).toBe(false);
      expect(loaded.memory.summary).not.toContain('base64');
      expect(loaded.memory).not.toHaveProperty('reasoning');
      expect([...store.history.imageNames()]).toEqual([]);
    } finally {
      store.close();
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
