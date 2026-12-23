"""A local Tk editor around the same validated YAML configuration used by the CLI."""

import secrets
import time
import tkinter as tk
from copy import deepcopy
from tkinter import filedialog, messagebox, ttk

from PIL import ImageTk

from .generator import SPLITS, Options, events, generate, validate
from .scenario_manager import load_config
from .view import DIM, INK, KINDS, LEVELS, SIZE, WHITE, View, label, order

BG, INPUT, TEAL = '#172737', '#263d50', '#5de3be'
FONT = 'Noto Sans CJK SC'
PARTS = dict(zip(SPLITS, ['训练集', '验证集', '测试集']))


def button(parent, text, command, primary=False):
    return tk.Button(
        parent,
        text=text,
        command=command,
        relief='flat',
        borderwidth=0,
        bg=TEAL if primary else INPUT,
        fg=INK if primary else WHITE,
        activebackground='#9cebd9',
        activeforeground=INK,
        cursor='hand2',
        font=(FONT, -14, 'bold'),
        padx=11,
        pady=6,
    )


def caption(parent, text, size=14, color=DIM):
    return tk.Label(parent, text=text, bg=parent['bg'], fg=color, font=(FONT, -size), anchor='w')


class Editor:
    def __init__(self, scene, db):
        self.s, self.db = scene, db
        self.running = False
        self.selected = None
        self.root = r = tk.Tk()
        r.title('Surgical-RUA    /    手术场景生成器')
        r.configure(bg=INK)
        r.resizable(False, False)
        r.option_add('*Font', (FONT, -14))
        r.option_add('*TCombobox*Listbox.font', (FONT, -14))
        style = ttk.Style(r)
        style.theme_use('clam')
        style.configure(
            'TCombobox',
            fieldbackground=INPUT,
            foreground=WHITE,
            background=INPUT,
            arrowcolor=WHITE,
            bordercolor=INPUT,
            padding=3,
        )
        style.map(
            'TCombobox',
            fieldbackground=[('readonly', INPUT)],
            foreground=[('readonly', WHITE)],
            selectbackground=[('readonly', INPUT)],
            selectforeground=[('readonly', WHITE)],
        )
        self.view = View(scene)
        self.controls = c = tk.Frame(r, bg=BG, padx=10, pady=8)
        c.grid(row=0, column=0, sticky='nsew')
        caption(c, 'Surgical-RUA    /    场景生成器', 17, TEAL).grid(
            row=0, columnspan=2, sticky='w', pady=(0, 10)
        )
        self.v = {}
        self.organs = {'': '自动选择'}
        self.organs.update({k: k for k, v in self.s.surface.registry.items() if v['visible_cells']})
        fields = [
            ('kind', '场景类型', KINDS.values()),
            ('difficulty', '难度', LEVELS.values()),
            ('split', '分区', PARTS.values()),
            ('seed', '随机种子', None),
            ('seconds', '时长  s', None),
        ]
        for name, title, unit in [('blood', '出血', 'mL/s'), ('smoke', '烟雾', 'U/s')]:
            fields.extend(
                [
                    (name + '_count', title + '数量', ['自动', '1', '2', '3']),
                    (name + '_organ', title + '组织', self.organs.values()),
                    (name + '_rate', unit + '  留空随机', None),
                ]
            )
        for row, (k, title, values) in enumerate(fields, 1):
            caption(c, title, 13).grid(row=row, column=0, sticky='w', pady=2, padx=(0, 9))
            var = self.v[k] = tk.StringVar()
            if values:
                field = ttk.Combobox(
                    c, textvariable=var, values=list(values), state='readonly', width=14
                )
            else:
                field = tk.Entry(
                    c,
                    textvariable=var,
                    bg=INPUT,
                    fg=WHITE,
                    insertbackground=WHITE,
                    relief='flat',
                    width=14,
                )
            field.grid(row=row, column=1, sticky='ew', pady=2, ipady=1)
        self.auto, self.markers = tk.BooleanVar(), tk.BooleanVar(value=True)
        for row, variable, title in [(12, self.auto, '自动吸引'), (13, self.markers, '显示污染源标记')]:
            tk.Checkbutton(
                c,
                text=title,
                variable=variable,
                bg=BG,
                fg=WHITE,
                activebackground=BG,
                selectcolor=INK,
                activeforeground=WHITE,
                command=self.draw if row == 13 else None,
            ).grid(row=row, columnspan=2, sticky='w')
        button(c, '生成并保存', self.generate, True).grid(row=14, columnspan=2, sticky='ew', pady=(8, 6))
        button(c, '换种子', self.randomize).grid(row=15, column=0, sticky='ew', padx=(0, 6))
        button(c, '编辑所选事件', self.edit).grid(row=15, column=1, sticky='ew')
        self.image = tk.Label(r, borderwidth=0, background=INK)
        self.image.grid(row=0, column=1, sticky='n')
        self.image.bind('<Button-1>', self.click)
        bar = tk.Frame(r, bg=INK, padx=12, pady=10)
        bar.grid(row=1, columnspan=2, sticky='ew')
        self.play = button(bar, '开始仿真', self.toggle, True)
        self.play.pack(side='left', padx=4)
        for text, cmd in [('重播本轮', self.replay), ('下一轮', self.next)]:
            button(bar, text, cmd).pack(side='left', padx=4)
        caption(bar, '场景历史').pack(side='left', padx=(25, 8))
        self.history = ttk.Combobox(bar, state='readonly', width=44)
        self.history.pack(side='left', padx=4)
        button(bar, '载入', self.load).pack(side='left', padx=4)
        button(bar, '打开 YAML', self.browse).pack(side='left', padx=4)
        button(bar, '另存 YAML', self.export).pack(side='left', padx=4)
        if scene.piper:
            button(bar, '双臂 / 术野', self.change_view).pack(side='left', padx=4)
        self.status = caption(r, '', 14)
        self.status.grid(row=2, columnspan=2, sticky='ew', padx=16, pady=(0, 12))
        r.bind('<BackSpace>', lambda e: self.next() if not isinstance(e.widget, tk.Entry) else None)
        r.bind('<F5>', lambda e: self.replay())
        r.protocol('WM_DELETE_WINDOW', r.destroy)
        self.sync()
        self.save()
        self.draw()
        self.hint('点右侧时间表选中事件，再点组织移动位置。红色 B 为出血点，蓝色 S 为电刀接触点。')

    def sync(self):
        meta, o = self.s.config['scenario'], self.s.options
        for name, text in {
            'kind': KINDS[meta['type']],
            'difficulty': LEVELS[meta['difficulty']],
            'split': PARTS[meta['split']],
            'seed': self.s.seed,
            'seconds': self.s.duration,
        }.items():
            self.v[name].set(text)
        self.auto.set(meta['auto_suction'])
        for k in ('blood', 'smoke'):
            self.v[k + '_rate'].set(getattr(o, k + '_rate') or '')
            self.v[k + '_count'].set(getattr(o, k + '_count') or '自动')
            self.v[k + '_organ'].set(self.organs[getattr(o, k + '_organ') or ''])

    def hint(self, text):
        self.status.config(text=text)

    def save(self):
        folder = self.db.register(self.s)
        self.paths = self.db.history()
        self.history['values'] = [f'{p.parent.parent.name}  /  {p.parent.name}' for p in self.paths]
        self.history.current(self.paths.index(folder / 'config.yaml'))
        self.hint(f'配置已保存到 {folder}/config.yaml')

    def export(self):
        import shutil

        src = self.db.folder / 'config.yaml'
        path = filedialog.asksaveasfilename(
            defaultextension='.yaml',
            initialfile=self.db.folder.name + '.yaml',
            filetypes=[('YAML', '*.yaml')],
        )
        if path:
            from pathlib import Path

            if Path(path).resolve().is_relative_to(self.db.root.resolve()):
                self.hint('历史配置已自动保存。请将副本另存到数据集目录以外。')
                return
            shutil.copyfile(src, path)
            self.hint(f'副本已保存到 {path}')

    def draw(self):
        photo = ImageTk.PhotoImage(self.view.draw(self.s, self.selected, self.markers.get()))
        self.image.configure(image=photo)
        self.image.photo = photo

    def change_view(self):
        self.view.wide = not self.view.wide
        self.draw()

    def pause(self):
        self.running = False
        self.play.config(text='继续仿真' if self.db.log else '开始仿真')

    def replace(self, cfg, options=None):
        validate(cfg, self.s.surface)
        self.pause()
        self.db.finish(self.s)
        self.s.reset(config=cfg, options=options)
        self.selected = None
        self.play.config(text='开始仿真')
        self.sync()
        self.save()
        self.draw()

    def generate(self):
        try:
            values = {k: v.get().strip() for k, v in self.v.items()}
            if not values['seed']:
                values['seed'] = str(secrets.randbits(32))
            seed = int(values.pop('seed'))
            for key, choices in [('kind', KINDS), ('difficulty', LEVELS), ('split', PARTS)]:
                values[key] = next(k for k, v in choices.items() if v == values[key])
            values['seconds'] = float(values['seconds'])
            for k in ['blood', 'smoke']:
                for f, cast in [('_count', int), ('_rate', float), ('_organ', str)]:
                    val = values[k + f]
                    values[k + f] = (
                        None
                        if val in ('', '自动', '自动选择') or values['kind'] not in (k, 'mixed')
                        else cast(val)
                    )
            options = Options(**values, auto=self.auto.get())
            self.replace(generate(self.s.surface, self.s.tissue, seed, options), options)
        except (ValueError, OSError) as exc:
            messagebox.showerror('无法生成场景', str(exc), parent=self.root)

    def randomize(self):
        self.v['seed'].set(str(secrets.randbits(32)))
        self.generate()

    def next(self):
        self.v['seed'].set(str(self.s.seed + 1))
        self.generate()

    def replay(self):
        self.replace(deepcopy(self.s.config))
        self.toggle()

    def load(self, path=None):
        try:
            cfg = load_config(path or self.paths[self.history.current()])
            m = cfg['scenario']
            self.replace(
                cfg,
                Options(
                    kind=m['type'],
                    difficulty=m['difficulty'],
                    seconds=m['duration'],
                    split=m['split'],
                    auto=m['auto_suction'],
                ),
            )
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror('无法载入场景', str(exc), parent=self.root)

    def browse(self):
        path = filedialog.askopenfilename(initialdir=self.db.root, filetypes=[('YAML', '*.yaml *.yml')])
        if path:
            self.load(path)

    def click(self, event):
        if event.x >= SIZE:
            row = (event.y - 101) // 62
            if 0 <= row < len(order(self.s)):
                item = order(self.s)[row]
                self.selected = item['id']
                self.pause()
                self.view.wide = False
                self.draw()
                name = self.s.surface.registry[item['organ']]['name']
                self.hint(
                    f'{label(item)}   {name}     点击组织更换位置，或按「编辑所选事件」修改参数。更改后从零开始。'
                )
        elif self.selected and not self.view.wide:
            try:
                cfg = deepcopy(self.s.config)
                item = next(e for e in events(cfg) if e['id'] == self.selected)
                item.update(self.view.pick(self.s, event.x, event.y))
                self.replace(cfg)
            except ValueError as exc:
                self.hint(str(exc))

    def edit(self):
        if not self.selected:
            self.hint('请先点击右侧时间表中的一行。')
            return
        self.pause()
        cfg = deepcopy(self.s.config)
        item = next(e for e in events(cfg) if e['id'] == self.selected)
        win = tk.Toplevel(self.root, bg=BG, padx=18, pady=16)
        win.title(f"{item['id']}  /  {item['organ']}")
        win.transient(self.root)
        win.grab_set()
        fields = [('start_time', '开始时间  s'), ('duration', '持续时间  s')]
        if 'rate' in item:
            fields += [
                ('rate', '峰值  mL/s'),
                ('ramp', '渐增时间  s'),
                ('initial_blood_volume', '初始积血  mL'),
            ]
        else:
            fields += [
                ('mode', '模式  cut / coag'),
                ('power', '相对功率'),
                ('emission_rate', '产烟速率  U/s'),
            ]
        inputs = {}
        for i, (k, desc) in enumerate(fields):
            caption(win, desc).grid(row=i, column=0, padx=6, pady=5, sticky='w')
            field = inputs[k] = tk.Entry(win, width=14)
            field.insert(0, str(item[k]))
            field.grid(row=i, column=1)

        def apply():
            try:
                for k, f in inputs.items():
                    item[k] = f.get().strip() if k == 'mode' else float(f.get())
                self.replace(cfg)
                win.destroy()
            except ValueError as exc:
                messagebox.showerror('事件无效', str(exc), parent=win)

        button(win, '保存为新场景', apply, True).grid(row=len(fields), columnspan=2, sticky='ew', pady=8)

    def toggle(self):
        if self.running:
            self.pause()
            return
        if self.s.elapsed >= self.s.duration - 1e-7:
            self.replace(deepcopy(self.s.config))
        if not self.db.log:
            self.db.begin(self.s)
        self.running = True
        self.play.config(text='暂停')
        self.hint('正在记录本轮结果。F5 从同一配置重播，Backspace 生成下一轮。')

    def tick(self):
        start = time.monotonic()
        if self.running:
            self.s.step(0.05)
            self.db.log.save(self.s)
            self.draw()
            if self.s.elapsed >= self.s.duration - 1e-7:
                self.db.finish(self.s)
                self.pause()
                self.hint(f'本轮结束。已保存到 {self.db.run}')
        self.root.after(max(1, 50 - int((time.monotonic() - start) * 1000)), self.tick)

    def run(self):
        self.root.after(50, self.tick)
        try:
            self.root.mainloop()
        finally:
            self.db.finish(self.s)
            self.view.close()
