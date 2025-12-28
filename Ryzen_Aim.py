import os
import json
import time
import math
import random
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import mss
import numpy as np
import win32api
import win32con
import win32gui
from ultralytics import YOLO
import onnxruntime as ort
try:
    import tkinter as tk
    from tkinter import messagebox
except Exception:
    tk = None
    messagebox = None

os.environ["OMP_NUM_THREADS"] = "4"

SKELETON_CONNECTIONS = [
    (16, 14), (14, 12), (17, 15), (15, 13), (12, 13), (6, 12), (7, 13),
    (6, 7), (6, 8), (7, 9), (8, 10), (9, 11), (2, 3), (1, 2), (1, 3),
    (2, 4), (3, 5), (4, 6), (5, 7)
]
SKELETON_COLORS = (0, 255, 255)
JOINT_COLOR = (0, 0, 255)

@dataclass
class Config:
    MODEL_PATH: str = "best.pt"
    ONNX_PATH: str = "best.onnx"
    ENGINE_PATH: str = "best.engine"
    
    MODEL_INPUT_SIZE: int = 640
    DEVICE: int = 0 
    
    FOV_SIZE: int = 640 

    PID_KP: float = 0.35 
    PID_KI: float = 0.0 
    PID_KD: float = 0.2 

    DEADZONE_RADIUS: float = 0.0 
    MAX_MOVE_SPEED: int = 60 
    FPS_LIMIT: int = 0 

    TARGET_LEAD_TIME: float = 0.05 

    CONFIDENCE_THRESHOLD: float = 0.20
    TARGET_CLASS: int = 0
    TARGET_CLASSES: list = field(default_factory=lambda: [0])
    AIM_KEYS: list = field(default_factory=lambda: [0x02])
    AIM_Y_RATIO: float = 0.30

    MOUSE_PRIORITY_RADIUS: float = 130.0
    MOUSE_PRIORITY_WEIGHT: float = 2.0
    BOX_RANDOMNESS: float = 0.0

    SHOW_WINDOW: bool = False
    WINDOW_NAME: str = "Ryzen Tracker v5 - With Speed Prediction"

CONFIG_FILE = "config.json"

KEY_NAME_TO_VK = {
    'RMB': 0x02,
    'LMB': 0x01,
    'MMB': 0x04,
    'SHIFT': 0x10,
    'CTRL': 0x11,
    'ALT': 0x12,
    'X1': 0x05,
    'X2': 0x06,
}

KEY_VK_TO_NAME = {v: k for k, v in KEY_NAME_TO_VK.items()}

def _format_key_list(values):
    out = []
    for v in values:
        try:
            v = int(v)
        except Exception:
            continue
        if v in KEY_VK_TO_NAME:
            out.append(KEY_VK_TO_NAME[v])
        elif 65 <= v <= 90:
            out.append(chr(v))
        else:
            out.append(hex(v))
    return ",".join(out)

def _format_int_list(values):
    return ",".join(str(int(v)) for v in values)

def _parse_key_list(value):
    if isinstance(value, list):
        return [int(v) for v in value]
    if not isinstance(value, str):
        return []
    items = [v.strip().upper() for v in value.split(',') if v.strip()]
    out = []
    for it in items:
        if it in KEY_NAME_TO_VK:
            out.append(KEY_NAME_TO_VK[it])
        elif len(it) == 1 and 'A' <= it <= 'Z':
            out.append(ord(it))
        else:
            try:
                out.append(int(it, 0))
            except Exception:
                pass
    return out

def _parse_int_list(value):
    if isinstance(value, list):
        return [int(v) for v in value]
    if not isinstance(value, str):
        return []
    out = []
    for it in value.split(','):
        it = it.strip()
        if not it:
            continue
        try:
            out.append(int(it, 0))
        except Exception:
            pass
    return out

def _cast_value(current, value):
    if isinstance(current, list):
        # leave list parsing to normalize step
        return value
    if isinstance(current, bool):
        if isinstance(value, str):
            return value.strip().lower() in ('1', 'true', 'yes', 'on')
        return bool(value)
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    return str(value)

def load_config():
    if not os.path.exists(CONFIG_FILE):
        return
    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for key in Config.__annotations__.keys():
            if key in data:
                current = getattr(Config, key)
                try:
                    setattr(Config, key, _cast_value(current, data[key]))
                except Exception:
                    pass
    except Exception:
        pass

def normalize_config():
    # AIM_KEYS accepts key names (RMB,LMB,SHIFT,...) or hex codes
    Config.AIM_KEYS = _parse_key_list(Config.AIM_KEYS)
    if not Config.AIM_KEYS:
        Config.AIM_KEYS = [0x02]
    # TARGET_CLASSES accepts comma-separated ints
    Config.TARGET_CLASSES = _parse_int_list(Config.TARGET_CLASSES) or [Config.TARGET_CLASS]

def save_config():
    data = {}
    for key in Config.__annotations__.keys():
        data[key] = getattr(Config, key)
    with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)

class MouseAccumulator:
    """Accumulates fractional mouse movements for sub-pixel accuracy."""
    def __init__(self):
        self.x = 0.0
        self.y = 0.0

    def add(self, dx: float, dy: float) -> Tuple[int, int]:
        self.x += dx
        self.y += dy
        ix = int(self.x)
        iy = int(self.y)
        self.x -= ix
        self.y -= iy
        return ix, iy

class RyzenTracker:
    def __init__(self):
        print("[+] Starting Ryzen Tracker v5 - With Speed Prediction")
        load_config()
        if not hasattr(Config, "TARGET_CLASSES"):
            Config.TARGET_CLASSES = [Config.TARGET_CLASS]
        if not hasattr(Config, "AIM_KEYS"):
            Config.AIM_KEYS = [0x02]
        if os.path.exists(Config.ENGINE_PATH):
            self.model = YOLO(Config.ENGINE_PATH)
            print("[INFO] Using TensorRT engine:", Config.ENGINE_PATH)
        else:
            self.model = YOLO(Config.ONNX_PATH if os.path.exists(Config.ONNX_PATH) else Config.MODEL_PATH)
        try:
            print("[INFO] ONNXRuntime providers:", ort.get_available_providers())
        except Exception as e:
            print("[WARN] Failed to query ONNXRuntime providers:", e)
        self.sct = mss.mss()
        self.acc = MouseAccumulator()

        w = win32api.GetSystemMetrics(0)
        h = win32api.GetSystemMetrics(1)
        half = Config.FOV_SIZE // 2
        self.area = {"top": h//2 - half, "left": w//2 - half, "width": Config.FOV_SIZE, "height": Config.FOV_SIZE}
        self.cx = Config.FOV_SIZE // 2
        self.cy = Config.FOV_SIZE // 2

        self.target = None
        self.prev_time = time.perf_counter()

        self.prev_target_center: Optional[Tuple[float, float]] = None
        self.target_velocity: Tuple[float, float] = (0.0, 0.0)

        self.scale_factor = Config.FOV_SIZE / Config.MODEL_INPUT_SIZE
        self.show_window = Config.SHOW_WINDOW
        self.config_gui_open = False

        # Screenshot settings
        self.last_screenshot_time = 0
        self.screenshot_dir = "screenshots"
        if not os.path.exists(self.screenshot_dir):
            os.makedirs(self.screenshot_dir)
        
    def refresh_from_config(self):
        w = win32api.GetSystemMetrics(0)
        h = win32api.GetSystemMetrics(1)
        half = Config.FOV_SIZE // 2
        self.area = {'top': h//2 - half, 'left': w//2 - half, 'width': Config.FOV_SIZE, 'height': Config.FOV_SIZE}
        self.cx = Config.FOV_SIZE // 2
        self.cy = Config.FOV_SIZE // 2
        self.scale_factor = Config.FOV_SIZE / Config.MODEL_INPUT_SIZE
        self.show_window = Config.SHOW_WINDOW

    def open_config_gui(self):
        if tk is None:
            print('[WARN] Tkinter not available. Cannot open config GUI.')
            return
        if self.config_gui_open:
            return
        self.config_gui_open = True
        load_config()
        normalize_config()

        root = tk.Tk()
        root.title('Ryzen Config')
        root.resizable(True, True)
        root.geometry('520x700')

        # スクロール可能なフレームを作成
        container = tk.Frame(root)
        container.pack(fill='both', expand=True)

        canvas = tk.Canvas(container, borderwidth=0)
        scrollbar = tk.Scrollbar(container, orient='vertical', command=canvas.yview)
        scrollable_frame = tk.Frame(canvas)

        scrollable_frame.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0, 0), window=scrollable_frame, anchor='nw')
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')

        # マウスホイールでスクロール
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), 'units')
        canvas.bind_all('<MouseWheel>', _on_mousewheel)

        parent = scrollable_frame  # 以降のウィジェットはparentに配置

        desc_map = {
            "MODEL_INPUT_SIZE": "推論入力サイズ(px)。大きいほど精度↑/速度↓。engine再生成が必要。",
            "FOV_SIZE": "検出範囲(px)。画面中央の正方形。大きいほど重い。",
            "PID_KP": "追従の強さ。大きいほど素早く動く。",
            "PID_KI": "積分項。微小なズレの補正に使う。",
            "PID_KD": "微分項。動きのブレ抑制。",
            "DEADZONE_RADIUS": "この半径内はマウスを動かさない(px)。",
            "MAX_MOVE_SPEED": "1フレームの最大移動量。",
            "FPS_LIMIT": "FPS上限(0=無制限)。",
            "TARGET_LEAD_TIME": "予測の先読み時間(秒)。",
            "CONFIDENCE_THRESHOLD": "検出の信頼度しきい値(0-1)。",
            "TARGET_CLASSES": "検出クラスIDの複数指定。例: 0,1,2",
            "AIM_Y_RATIO": "狙う高さ(0=上端, 1=下端)。",
            "MOUSE_PRIORITY_RADIUS": "マウス周辺優先範囲(px)。",
            "MOUSE_PRIORITY_WEIGHT": "マウス優先の強さ。",
            "BOX_RANDOMNESS": "狙う位置のランダム性(割合)。",
            "SHOW_WINDOW": "起動時にGUI表示するか。",
            "AIM_KEYS": "エイム開始キー。例: RMB, LMB, SHIFT, 0x02",
            "WINDOW_NAME": "表示ウィンドウ名。",
            "MODEL_PATH": ".ptモデルのパス。",
            "ONNX_PATH": ".onnxモデルのパス。",
            "ENGINE_PATH": ".engineモデルのパス。",
        }

        desc_var = tk.StringVar(value="項目をクリックすると説明が表示されます。")
        desc_label = tk.Label(parent, textvariable=desc_var, justify="left", wraplength=420)

        row = 0
        fields = [
            'MODEL_INPUT_SIZE', 'FOV_SIZE', 'PID_KP', 'PID_KI', 'PID_KD',
            'DEADZONE_RADIUS', 'MAX_MOVE_SPEED', 'FPS_LIMIT', 'TARGET_LEAD_TIME',
            'CONFIDENCE_THRESHOLD', 'TARGET_CLASSES', 'AIM_Y_RATIO', 'MOUSE_PRIORITY_RADIUS',
            'MOUSE_PRIORITY_WEIGHT', 'BOX_RANDOMNESS', 'SHOW_WINDOW',
            'AIM_KEYS', 'WINDOW_NAME', 'MODEL_PATH', 'ONNX_PATH', 'ENGINE_PATH'
        ]
        live_fields = {
            "FOV_SIZE", "PID_KP", "PID_KI", "PID_KD", "DEADZONE_RADIUS",
            "MAX_MOVE_SPEED", "FPS_LIMIT", "TARGET_LEAD_TIME", "CONFIDENCE_THRESHOLD",
            "AIM_Y_RATIO", "MOUSE_PRIORITY_RADIUS", "MOUSE_PRIORITY_WEIGHT", "BOX_RANDOMNESS",
            "SHOW_WINDOW"
        }
        slider_specs = {
            "MODEL_INPUT_SIZE": ("int", 64, 1280, 32),
            "FOV_SIZE": ("int", 64, 1280, 16),
            "PID_KP": ("float", 0.0, 2.0, 0.01),
            "PID_KI": ("float", 0.0, 1.0, 0.01),
            "PID_KD": ("float", 0.0, 2.0, 0.01),
            "DEADZONE_RADIUS": ("float", 0.0, 200.0, 1.0),
            "MAX_MOVE_SPEED": ("int", 1, 200, 1),
            "FPS_LIMIT": ("int", 0, 240, 1),
            "TARGET_LEAD_TIME": ("float", 0.0, 0.2, 0.005),
            "CONFIDENCE_THRESHOLD": ("float", 0.0, 1.0, 0.01),
            "AIM_Y_RATIO": ("float", 0.0, 1.0, 0.01),
            "MOUSE_PRIORITY_RADIUS": ("float", 0.0, 400.0, 1.0),
            "MOUSE_PRIORITY_WEIGHT": ("float", 0.0, 5.0, 0.05),
            "BOX_RANDOMNESS": ("float", 0.0, 1.0, 0.01),
        }
        vars_map = {}
        for key in fields:
            val = getattr(Config, key)
            if key == "AIM_KEYS" and isinstance(val, list):
                val = _format_key_list(val)
            if key == "TARGET_CLASSES" and isinstance(val, list):
                val = _format_int_list(val)
            tk.Label(parent, text=key).grid(row=row, column=0, sticky='w', padx=6, pady=3)
            if isinstance(val, bool):
                v = tk.BooleanVar(value=val)
                cb = tk.Checkbutton(parent, variable=v)
                cb.grid(row=row, column=1, sticky='w', padx=6, pady=3, columnspan=2)
                cb.bind("<FocusIn>", lambda e, k=key: desc_var.set(desc_map.get(k, "")))
                cb.bind("<Button-1>", lambda e, k=key: desc_var.set(desc_map.get(k, "")))
                if key in live_fields:
                    def _apply_bool(var=v, k=key):
                        try:
                            setattr(Config, k, bool(var.get()))
                            self.refresh_from_config()
                            save_config()
                        except Exception:
                            pass
                    v.trace_add("write", lambda *args, fn=_apply_bool: fn())
                vars_map[key] = v
            elif key in slider_specs:
                kind, vmin, vmax, step = slider_specs[key]
                if kind == "int":
                    v = tk.IntVar(value=int(val))
                else:
                    v = tk.DoubleVar(value=float(val))
                scale = tk.Scale(parent, from_=vmin, to=vmax, orient="horizontal", resolution=step, variable=v, length=240)
                scale.grid(row=row, column=1, padx=6, pady=3, sticky='w')
                ent_var = tk.StringVar(value=str(val))
                ent = tk.Entry(parent, textvariable=ent_var, width=10)
                ent.grid(row=row, column=2, padx=6, pady=3, sticky='w')
                def _sync_entry(var=ent_var, var2=v):
                    var.set(str(var2.get()))
                def _sync_scale(event, var=ent_var, var2=v, k=kind):
                    try:
                        if k == "int":
                            var2.set(int(float(var.get())))
                        else:
                            var2.set(float(var.get()))
                    except Exception:
                        pass
                scale.bind("<ButtonRelease-1>", lambda e, k=key: desc_var.set(desc_map.get(k, "")))
                scale.bind("<FocusIn>", lambda e, k=key: desc_var.set(desc_map.get(k, "")))
                ent.bind("<FocusIn>", lambda e, k=key: desc_var.set(desc_map.get(k, "")))
                ent.bind("<Return>", _sync_scale)
                ent.bind("<FocusOut>", _sync_scale)
                v.trace_add("write", lambda *args, fn=_sync_entry: fn())
                if key in live_fields:
                    def _apply_live(var2=v, k=key):
                        try:
                            setattr(Config, k, _cast_value(getattr(Config, k), var2.get()))
                            self.refresh_from_config()
                            save_config()
                        except Exception:
                            pass
                    v.trace_add("write", lambda *args, fn=_apply_live: fn())
                vars_map[key] = ent_var
            else:
                v = tk.StringVar(value=str(val))
                ent = tk.Entry(parent, textvariable=v, width=32)
                ent.grid(row=row, column=1, padx=6, pady=3, columnspan=2, sticky='w')
                ent.bind("<FocusIn>", lambda e, k=key: desc_var.set(desc_map.get(k, "")))
                vars_map[key] = v
            row += 1

        desc_label.grid(row=row, column=0, columnspan=3, padx=6, pady=6, sticky='w')
        row += 1

        tk.Label(parent, text='Note: If MODEL_INPUT_SIZE changes, rebuild engine.').grid(row=row, column=0, columnspan=3, padx=6, pady=6, sticky='w')
        row += 1

        def on_save():
            try:
                for key, v in vars_map.items():
                    current = getattr(Config, key)
                    new_val = v.get()
                    setattr(Config, key, _cast_value(current, new_val))
                normalize_config()
                save_config()
                self.refresh_from_config()
                if not Config.AIM_KEYS or not Config.TARGET_CLASSES:
                    if messagebox:
                        messagebox.showwarning('Warning', 'AIM_KEYS または TARGET_CLASSES が空です。既定値に戻しました。')
                if messagebox:
                    messagebox.showinfo('Saved', 'Config saved. Some changes may require restart.')
                root.destroy()
            except Exception as e:
                if messagebox:
                    messagebox.showerror('Error', str(e))

        def on_cancel():
            root.destroy()

        btn_frame = tk.Frame(parent)
        btn_frame.grid(row=row, column=0, columnspan=2, pady=6)
        tk.Button(btn_frame, text='Save & Apply', command=on_save, width=14).pack(side='left', padx=4)
        tk.Button(btn_frame, text='Cancel', command=on_cancel, width=10).pack(side='left', padx=4)

        def on_close():
            root.destroy()

        root.protocol('WM_DELETE_WINDOW', on_close)
        root.mainloop()
        self.config_gui_open = False

    def get_target(self, results):
        """Selects the best target based on proximity to the center and mouse."""
        if not results[0].boxes: return None
        
        boxes_scaled = results[0].boxes.xyxy.cpu().numpy() * self.scale_factor
        confs = results[0].boxes.conf.cpu().numpy()

        mx_global, my_global = win32api.GetCursorPos()

        mx_rel = mx_global - self.area["left"]
        my_rel = my_global - self.area["top"]
        
        is_mouse_in_fov = (0 <= mx_rel < Config.FOV_SIZE) and (0 <= my_rel < Config.FOV_SIZE)
        
        best = None
        best_score = 99999

        for (x1,y1,x2,y2), conf in zip(boxes_scaled, confs):
            if conf < Config.CONFIDENCE_THRESHOLD: continue
            
            cx = (x1 + x2) / 2
            cy = y1 + (y2 - y1) * Config.AIM_Y_RATIO 

            dist_to_mouse = math.hypot(cx - mx_rel, cy - my_rel)
            
            score = math.hypot(cx - self.cx, cy - self.cy) 

            if is_mouse_in_fov and dist_to_mouse < Config.MOUSE_PRIORITY_RADIUS:
                weight_factor = (1 - (dist_to_mouse / Config.MOUSE_PRIORITY_RADIUS)) * Config.MOUSE_PRIORITY_WEIGHT
                score = score * (1 - min(weight_factor, 1.0))

            if is_mouse_in_fov and dist_to_mouse < Config.DEADZONE_RADIUS * 2:
                score = 0.0

            if score < best_score:
                best_score = score
                best = (cx, cy, x1, y1, x2, y2)

        return best
    
    def draw_keypoints(self, frame, keypoints_data):
        """Draws the skeleton keypoints and connections on the frame."""
        keypoints = keypoints_data.xy.cpu().numpy() * self.scale_factor 
        
        for kps in keypoints:
            for connection in SKELETON_CONNECTIONS:
                p1_index, p2_index = connection
                p1 = tuple(map(int, kps[p1_index - 1]))
                p2 = tuple(map(int, kps[p2_index - 1]))
                
                if p1[0] > 0 and p2[0] > 0:
                    cv2.line(frame, p1, p2, SKELETON_COLORS, 2)

            for kp in kps:
                x, y = map(int, kp)
                if x > 0 and y > 0:
                    cv2.circle(frame, (x, y), 3, JOINT_COLOR, -1)
        
        return True

    def run(self):
        print("HOLD RIGHT MOUSE BUTTON 竊・AIMBOT ACTIVE")
        print("ETC.")
        
        if self.show_window:
            cv2.namedWindow(Config.WINDOW_NAME, cv2.WINDOW_NORMAL)
            
            time.sleep(0.1) 
            hwnd = win32gui.FindWindow(None, Config.WINDOW_NAME)
            
            if hwnd:
                win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0, win32con.SWP_NOMOVE | win32con.SWP_NOSIZE)

        while True:
            loop_start = time.perf_counter()
            img = np.array(self.sct.grab(self.area))
            
            frame = img[:, :, :3].copy() 

            now = time.perf_counter()
            dt = min(now - self.prev_time, 0.1) 
            self.prev_time = now

            resized_frame = cv2.resize(frame, (Config.MODEL_INPUT_SIZE, Config.MODEL_INPUT_SIZE))
            
            results = self.model(resized_frame, verbose=False, imgsz=Config.MODEL_INPUT_SIZE, classes=Config.TARGET_CLASSES, device=Config.DEVICE)
            
            self.target = self.get_target(results)
            
            keypoints_detected = hasattr(results[0], 'keypoints') and results[0].keypoints is not None and len(results[0].keypoints.xy) > 0

            mx, my = win32api.GetCursorPos()
            rel_mx = mx - self.area["left"]
            rel_my = my - self.area["top"]

            if self.target is not None:
                tx, ty, _, _, _, _ = self.target
                current_target_center = (tx, ty)

                if self.prev_target_center is not None and dt > 0:
                    prev_tx, prev_ty = self.prev_target_center
                    vx = (tx - prev_tx) / dt
                    vy = (ty - prev_ty) / dt
                    self.target_velocity = (vx, vy)
                
                self.prev_target_center = current_target_center
            else:
                self.prev_target_center = None
                self.target_velocity = (0.0, 0.0)

            aim_key_pressed = any(win32api.GetAsyncKeyState(k) & 0x8000 for k in Config.AIM_KEYS)

            if aim_key_pressed and self.target is not None:
                tx, ty, x1, y1, x2, y2 = self.target

                vx, vy = self.target_velocity
                pred_tx = tx + vx * Config.TARGET_LEAD_TIME
                pred_ty = ty + vy * Config.TARGET_LEAD_TIME

                rand_x = random.uniform(-Config.BOX_RANDOMNESS, Config.BOX_RANDOMNESS) * (x2 - x1)
                rand_y = random.uniform(-Config.BOX_RANDOMNESS, Config.BOX_RANDOMNESS) * (y2 - y1)
                aim_x = pred_tx + rand_x
                aim_y = pred_ty + rand_y

                dx = (aim_x - self.cx) * 1.05
                dy = (aim_y - self.cy) * 1.05

                dist = math.hypot(dx, dy)
                if dist > Config.DEADZONE_RADIUS:

                    move_x = dx * Config.PID_KP
                    move_y = dy * Config.PID_KP

                    speed = Config.MAX_MOVE_SPEED
                    if dist < 100:
                         speed *= (dist / 100)

                    move_x = np.clip(move_x, -speed, speed)
                    move_y = np.clip(move_y, -speed, speed)

                    mx_move, my_move = self.acc.add(move_x, move_y)
                    if mx_move or my_move:
                        win32api.mouse_event(win32con.MOUSEEVENTF_MOVE, mx_move, my_move)

            # Screenshot capture when aim key is pressed (every 0.5 seconds)
            if aim_key_pressed:
                current_time = time.perf_counter()
                if current_time - self.last_screenshot_time >= 0.5:
                    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")[:-3]
                    screenshot_path = os.path.join(self.screenshot_dir, f"{timestamp}.png")
                    cv2.imwrite(screenshot_path, frame)
                    self.last_screenshot_time = current_time 

            # Open config GUI with F2 key
            if win32api.GetAsyncKeyState(0x71) & 1:
                self.open_config_gui()

            # Toggle GUI with HOME key
            if win32api.GetAsyncKeyState(0x24) & 1:
                self.show_window = not self.show_window
                if self.show_window:
                    cv2.namedWindow(Config.WINDOW_NAME, cv2.WINDOW_NORMAL)
                    time.sleep(0.1)
                    hwnd = win32gui.FindWindow(None, Config.WINDOW_NAME)
                    if hwnd:
                        win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0, win32con.SWP_NOMOVE | win32con.SWP_NOSIZE)
                else:
                    try:
                        cv2.destroyWindow(Config.WINDOW_NAME)
                    except cv2.error:
                        pass

            if self.show_window:
                
                if keypoints_detected:
                    self.draw_keypoints(frame, results[0].keypoints)
                
                if self.target:
                    tx, ty, x1, y1, x2, y2 = self.target
                    vx, vy = self.target_velocity
                    
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
                    
                    cv2.circle(frame, (int(tx), int(ty)), 8, (0,0,255), -1) 
                    
                    pred_tx = tx + vx * Config.TARGET_LEAD_TIME 
                    pred_ty = ty + vy * Config.TARGET_LEAD_TIME
                    cv2.circle(frame, (int(pred_tx), int(pred_ty)), 8, (0,255,255), 2) 
                    
                    cv2.line(frame, (int(tx), int(ty)), (int(rel_mx), int(rel_my)), (255,0,0), 2)

                cv2.circle(frame, (int(rel_mx), int(rel_my)), 14, (255,255,255), 3)
                cv2.line(frame, (int(rel_mx-18), int(rel_my)), (int(rel_mx+18), int(rel_my)), (255,255,255), 3)
                cv2.line(frame, (int(rel_mx), int(rel_my-18)), (int(rel_mx), int(rel_my+18)), (255,255,255), 3)

                vx, vy = self.target_velocity
                speed_mag = math.hypot(vx, vy)
                
                cv2.putText(frame, "AIMBOT ACTIVE" if any(win32api.GetAsyncKeyState(k) & 0x8000 for k in Config.AIM_KEYS) else "HOLD RMB",
                            (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
                cv2.putText(frame, f"FPS: {int(1/dt)}", (5, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                cv2.putText(frame, f"TGT Speed: {int(speed_mag)} px/s", (5, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 150, 255), 2)
                
                cv2.imshow(Config.WINDOW_NAME, frame)

            if self.show_window:
                if cv2.waitKey(1) == ord('q'):
                    break

            # FPS cap (0 = unlimited)
            if Config.FPS_LIMIT and Config.FPS_LIMIT > 0:
                target_dt = 1.0 / Config.FPS_LIMIT
                elapsed = time.perf_counter() - loop_start
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)

        cv2.destroyAllWindows()

if __name__ == "__main__":
    RyzenTracker().run()
