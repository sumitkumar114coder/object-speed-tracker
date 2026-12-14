import os
import sys
import time
import math
from collections import deque
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import customtkinter as ctk

# Set appearance mode and color theme
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class SpeedTrackerApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Speed Sense - Real-time Object Speed Tracker")
        self.geometry("1100x700")
        self.minsize(900, 600)

        # Video variables
        self.cap = None
        self.video_path = None
        self.fps = 30.0
        self.frame_delay = 33  # ms
        self.total_frames = 0
        self.current_frame_idx = 0
        self.is_playing = False
        self.original_frame = None
        self.display_frame = None
        
        # Scaling variables
        self.scale_x = 1.0
        self.scale_y = 1.0

        # Calibration variables
        self.calib_start_canvas = None
        self.calib_end_canvas = None
        self.calib_start_real = None  # Coordinates in original frame scale
        self.calib_end_real = None
        self.meters_per_pixel = 0.005  # Default: 1 pixel = 5mm. Allows speed tracking out-of-the-box.
        
        # Tracking variables
        self.tracking_mode = "Box"  # "Box" or "Color"
        self.tracker_type = "CSRT"  # "CSRT", "KCF", "MIL", "Color (HSV)"
        self.tracker = None
        self.tracked_box_real = None  # (x, y, w, h) in original frame scale
        self.is_tracking = False
        
        # Color tracking variables
        self.target_hsv = None  # (h, s, v) center
        self.lower_hsv = None
        self.upper_hsv = None

        # Speed estimation variables
        self.speed_unit = "km/h"  # "km/h", "mph", "m/s"
        self.trail_positions = deque(maxlen=30)  # Trail coordinates in original frame scale
        self.trail_speeds = deque(maxlen=30)  # Speeds matching trail positions
        self.speed_history = []  # For plotting
        self.max_speed = 0.0
        self.current_speed = 0.0
        self.displayed_speed = 0.0
        self.last_ui_update_time = 0.0
        self.last_track_time = 0.0
        self.last_track_pos = None  # (cx, cy)
        
        # GUI Interaction states
        self.interaction_state = "none"  # "none", "calibrating", "selecting_box", "selecting_color"
        self.drag_start = None
        self.drag_rect_id = None
        self.drag_line_id = None

        # Create Layout
        self.setup_ui()

        # Update loop
        self.update_loop_active = True
        self.after(10, self.video_processing_step)

    def setup_ui(self):
        # Configure Grid Layout (1 row, 2 columns: Sidebar & Main Area)
        self.grid_columnconfigure(0, weight=0, minsize=280)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ================= SIDEBAR PANEL =================
        sidebar = ctk.CTkFrame(self, corner_radius=0)
        sidebar.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)
        sidebar.grid_rowconfigure(9, weight=1)  # Bottom spacer

        # App Title
        title_label = ctk.CTkLabel(sidebar, text="⚡ SPEED SENSE", font=ctk.CTkFont(size=20, weight="bold"))
        title_label.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="w")
        
        subtitle_label = ctk.CTkLabel(sidebar, text="Video Speed Estimator", font=ctk.CTkFont(size=12, slant="italic"), text_color="gray")
        subtitle_label.grid(row=0, column=0, padx=20, pady=(45, 15), sticky="w")

        # Section 1: Video Source
        source_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        source_frame.grid(row=1, column=0, padx=15, pady=5, sticky="ew")
        source_frame.grid_columnconfigure((0, 1), weight=1)

        self.btn_load_video = ctk.CTkButton(source_frame, text="Load Video", command=self.load_video_dialog, height=35)
        self.btn_load_video.grid(row=0, column=0, padx=(0, 5), pady=5, sticky="ew")

        self.btn_webcam = ctk.CTkButton(source_frame, text="Use Webcam", command=self.start_webcam, height=35, fg_color="#2c3e50", hover_color="#34495e")
        self.btn_webcam.grid(row=0, column=1, padx=(5, 0), pady=5, sticky="ew")

        # Section 2: Calibration
        calib_frame = ctk.CTkLabel(sidebar, text="1. Calibration", font=ctk.CTkFont(size=14, weight="bold"), anchor="w")
        calib_frame.grid(row=2, column=0, padx=20, pady=(15, 5), sticky="w")

        self.btn_draw_calib = ctk.CTkButton(sidebar, text="📏 Draw Calibration Line", command=self.enter_calibration_mode, fg_color="#2980b9", hover_color="#3498db")
        self.btn_draw_calib.grid(row=3, column=0, padx=20, pady=5, sticky="ew")

        real_dist_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        real_dist_frame.grid(row=4, column=0, padx=20, pady=5, sticky="ew")
        real_dist_frame.grid_columnconfigure(0, weight=1)
        real_dist_frame.grid_columnconfigure(1, weight=0)

        self.entry_calib_dist = ctk.CTkEntry(real_dist_frame, placeholder_text="Known length")
        self.entry_calib_dist.insert(0, "1.0")
        self.entry_calib_dist.grid(row=0, column=0, padx=(0, 5), pady=0, sticky="ew")
        
        self.lbl_meters = ctk.CTkLabel(real_dist_frame, text="meters")
        self.lbl_meters.grid(row=0, column=1, padx=(5, 0), pady=0)

        self.lbl_calib_status = ctk.CTkLabel(sidebar, text="Status: Default Scale (5mm/px)", text_color="#e67e22", font=ctk.CTkFont(size=11))
        self.lbl_calib_status.grid(row=5, column=0, padx=20, pady=(0, 5), sticky="w")

        # Section 3: Tracking Setup
        track_label = ctk.CTkLabel(sidebar, text="2. Tracking Control", font=ctk.CTkFont(size=14, weight="bold"), anchor="w")
        track_label.grid(row=6, column=0, padx=20, pady=(15, 5), sticky="w")

        # Tracker Type Dropdown
        self.dropdown_tracker = ctk.CTkOptionMenu(sidebar, values=["CSRT (Precise Box)", "KCF (Fast Box)", "MIL (Robust Box)", "Color (HSV Click)"], command=self.change_tracker_type)
        self.dropdown_tracker.grid(row=7, column=0, padx=20, pady=5, sticky="ew")

        # Selection Action
        self.btn_select_object = ctk.CTkButton(sidebar, text="🎯 Double-click Video to Track Box", command=self.enter_object_selection, fg_color="#27ae60", hover_color="#2ecc71")
        self.btn_select_object.grid(row=8, column=0, padx=20, pady=5, sticky="ew")

        # Section 4: Settings & Metrics
        settings_label = ctk.CTkLabel(sidebar, text="3. Settings & Unit", font=ctk.CTkFont(size=14, weight="bold"), anchor="w")
        settings_label.grid(row=9, column=0, padx=20, pady=(15, 5), sticky="w")

        self.dropdown_unit = ctk.CTkOptionMenu(sidebar, values=["km/h", "mph", "m/s"], command=self.change_speed_unit)
        self.dropdown_unit.grid(row=10, column=0, padx=20, pady=5, sticky="ew")

        # Slider for smoothing
        smooth_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        smooth_frame.grid(row=11, column=0, padx=20, pady=5, sticky="ew")
        self.lbl_smooth = ctk.CTkLabel(smooth_frame, text="Smoothing: 0.20", font=ctk.CTkFont(size=11))
        self.lbl_smooth.pack(anchor="w")
        self.slider_smooth = ctk.CTkSlider(smooth_frame, from_=0.01, to=0.9, number_of_steps=100, command=self.update_smooth_label)
        self.slider_smooth.set(0.20)
        self.slider_smooth.pack(fill="x")

        # Reset Stats Button
        self.btn_reset = ctk.CTkButton(sidebar, text="🔄 Reset Tracker & Stats", command=self.reset_tracking_stats, fg_color="#7f8c8d", hover_color="#95a5a6")
        self.btn_reset.grid(row=12, column=0, padx=20, pady=(15, 5), sticky="ew")


        # ================= MAIN WORK AREA =================
        main_area = ctk.CTkFrame(self, corner_radius=0, fg_color="#1a1a1a")
        main_area.grid(row=0, column=1, sticky="nsew", padx=0, pady=0)
        main_area.grid_columnconfigure(0, weight=1)
        main_area.grid_rowconfigure(0, weight=0)  # Top Metrics Bar
        main_area.grid_rowconfigure(1, weight=1)  # Canvas Panel
        main_area.grid_rowconfigure(2, weight=0)  # Playback Controls
        main_area.grid_rowconfigure(3, weight=0)  # Graph Panel

        # 1. Top Metrics Bar
        metrics_bar = ctk.CTkFrame(main_area, height=80, corner_radius=8, fg_color="#2c3e50")
        metrics_bar.grid(row=0, column=0, padx=15, pady=(15, 10), sticky="ew")
        metrics_bar.grid_columnconfigure((0, 1, 2), weight=1)

        # Real-time Speed Metric
        speed_metric_frame = ctk.CTkFrame(metrics_bar, fg_color="transparent")
        speed_metric_frame.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        self.lbl_speed_val = ctk.CTkLabel(speed_metric_frame, text="0.0", font=ctk.CTkFont(size=32, weight="bold"), text_color="#2ecc71")
        self.lbl_speed_val.pack()
        lbl_speed_title = ctk.CTkLabel(speed_metric_frame, text="CURRENT SPEED", font=ctk.CTkFont(size=10, weight="bold"), text_color="#bdc3c7")
        lbl_speed_title.pack()

        # Max Speed Metric
        max_speed_frame = ctk.CTkFrame(metrics_bar, fg_color="transparent")
        max_speed_frame.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        self.lbl_max_speed_val = ctk.CTkLabel(max_speed_frame, text="0.0", font=ctk.CTkFont(size=32, weight="bold"), text_color="#e74c3c")
        self.lbl_max_speed_val.pack()
        lbl_max_speed_title = ctk.CTkLabel(max_speed_frame, text="MAX SPEED RECORDED", font=ctk.CTkFont(size=10, weight="bold"), text_color="#bdc3c7")
        lbl_max_speed_title.pack()

        # Calibration ratio info
        ratio_frame = ctk.CTkFrame(metrics_bar, fg_color="transparent")
        ratio_frame.grid(row=0, column=2, padx=10, pady=10, sticky="nsew")
        self.lbl_ratio_val = ctk.CTkLabel(ratio_frame, text="200.0", font=ctk.CTkFont(size=20, weight="bold"), text_color="#f1c40f")
        self.lbl_ratio_val.pack(pady=(5, 0))
        lbl_ratio_title = ctk.CTkLabel(ratio_frame, text="CALIBRATION SCALE (px/m)", font=ctk.CTkFont(size=10, weight="bold"), text_color="#bdc3c7")
        lbl_ratio_title.pack()

        # 2. Video Canvas Panel
        self.canvas_container = ctk.CTkFrame(main_area, fg_color="#111111", corner_radius=8)
        self.canvas_container.grid(row=1, column=0, padx=15, pady=5, sticky="nsew")
        self.canvas_container.grid_rowconfigure(0, weight=1)
        self.canvas_container.grid_columnconfigure(0, weight=1)

        # Standard Tkinter Canvas for full coordinate control and custom drawings
        self.video_canvas = tk.Canvas(self.canvas_container, bg="#111111", bd=0, highlightthickness=0)
        self.video_canvas.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        
        # Bind Mouse Interactions
        self.video_canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.video_canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.video_canvas.bind("<ButtonRelease-1>", self.on_mouse_up)
        self.video_canvas.bind("<Double-Button-1>", self.on_double_click)
        
        # Resize callback
        self.video_canvas.bind("<Configure>", self.on_canvas_resize)

        # 3. Playback Controls
        playback_frame = ctk.CTkFrame(main_area, height=60, corner_radius=8, fg_color="transparent")
        playback_frame.grid(row=2, column=0, padx=15, pady=5, sticky="ew")
        playback_frame.grid_columnconfigure(0, weight=1) # Left spacer
        playback_frame.grid_columnconfigure((1, 2, 3), weight=0) # Controls
        playback_frame.grid_columnconfigure(4, weight=1) # Right spacer

        self.btn_play_pause = ctk.CTkButton(playback_frame, text="▶ Play", command=self.toggle_play_pause, width=100, height=35, fg_color="#16a085", hover_color="#1abc9c")
        self.btn_play_pause.grid(row=0, column=1, padx=5, pady=10)

        self.btn_step_frame = ctk.CTkButton(playback_frame, text="⏭ Step Frame", command=self.step_one_frame, width=100, height=35, fg_color="#2c3e50", hover_color="#34495e")
        self.btn_step_frame.grid(row=0, column=2, padx=5, pady=10)

        # Frame progress slider / timeline
        self.timeline_slider = ctk.CTkSlider(playback_frame, from_=0, to=100, number_of_steps=100, command=self.on_timeline_slide, width=250)
        self.timeline_slider.set(0)
        self.timeline_slider.grid(row=0, column=3, padx=15, pady=10)
        self.timeline_slider.configure(state="disabled")

        # 4. Telemetry Graph Panel
        self.graph_frame = ctk.CTkFrame(main_area, height=130, corner_radius=8, fg_color="#262626")
        self.graph_frame.grid(row=3, column=0, padx=15, pady=(5, 15), sticky="ew")
        self.graph_frame.grid_rowconfigure(0, weight=1)
        self.graph_frame.grid_columnconfigure(0, weight=1)

        self.graph_canvas = tk.Canvas(self.graph_frame, bg="#262626", bd=0, highlightthickness=0, height=100)
        self.graph_canvas.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

    # ================= EVENT HANDLERS & MODES =================

    def update_smooth_label(self, val):
        self.lbl_smooth.configure(text=f"Smoothing: {val:.2f}")

    def change_tracker_type(self, val):
        self.tracker_type = val.split(" ")[0]
        if "Color" in val:
            self.tracking_mode = "Color"
            self.btn_select_object.configure(text="🎯 Double-click Video to Track Color")
        else:
            self.tracking_mode = "Box"
            self.btn_select_object.configure(text="🎯 Double-click Video to Draw Box")
        self.reset_tracker()

    def change_speed_unit(self, val):
        old_unit = self.speed_unit
        self.speed_unit = val
        
        # Convert max speed and current speed to new unit
        conversion_factors = {
            ("km/h", "mph"): 0.621371,
            ("km/h", "m/s"): 1.0 / 3.6,
            ("mph", "km/h"): 1.60934,
            ("mph", "m/s"): 0.44704,
            ("m/s", "km/h"): 3.6,
            ("m/s", "mph"): 2.23694
        }
        
        factor = conversion_factors.get((old_unit, val), 1.0)
        self.max_speed *= factor
        self.current_speed *= factor
        self.displayed_speed *= factor
        
        # Convert history
        self.speed_history = [s * factor for s in self.speed_history]
        
        # Update displays
        self.lbl_speed_val.configure(text=f"{self.displayed_speed:.1f} {self.speed_unit}")
        self.lbl_max_speed_val.configure(text=f"{self.max_speed:.1f} {self.speed_unit}")
        self.draw_telemetry_graph()

    def enter_calibration_mode(self):
        if self.original_frame is None:
            messagebox.showwarning("Warning", "Please load a video or open webcam first!")
            return
        
        self.is_playing = False
        self.btn_play_pause.configure(text="▶ Play")
        
        self.interaction_state = "calibrating"
        self.video_canvas.configure(cursor="crosshair")
        self.btn_draw_calib.configure(text="📏 Drag line on video...", fg_color="#e67e22")
        # Restore button text for select object
        if self.tracking_mode == "Color":
            self.btn_select_object.configure(text="🎯 Double-click Video to Track Color", fg_color="#27ae60")
        else:
            self.btn_select_object.configure(text="🎯 Double-click Video to Draw Box", fg_color="#27ae60")

    def enter_object_selection(self):
        if self.original_frame is None:
            messagebox.showwarning("Warning", "Please load a video or open webcam first!")
            return
        
        self.is_playing = False
        self.btn_play_pause.configure(text="▶ Play")
        
        self.btn_draw_calib.configure(text="📏 Draw Calibration Line", fg_color="#2980b9") # Reset
        
        if self.tracking_mode == "Box":
            self.interaction_state = "selecting_box"
            self.video_canvas.configure(cursor="sizing")
            self.btn_select_object.configure(text="🎯 Drag box on video...", fg_color="#e67e22")
        else:
            self.interaction_state = "selecting_color"
            self.video_canvas.configure(cursor="hand2")
            self.btn_select_object.configure(text="🎯 Click color on video...", fg_color="#e67e22")

    # ================= MOUSE DRAWING LOGIC =================

    def on_mouse_down(self, event):
        if self.original_frame is None:
            return

        cx, cy = event.x, event.y
        # Convert canvas coordinates to original image coordinates
        rx = cx / self.scale_x
        ry = cy / self.scale_y

        self.drag_start = (cx, cy)
        self.drag_start_real = (rx, ry)

        if self.interaction_state == "calibrating":
            if self.drag_line_id:
                self.video_canvas.delete(self.drag_line_id)
            self.drag_line_id = self.video_canvas.create_line(cx, cy, cx, cy, fill="#e74c3c", width=3, dash=(4, 4))
            
        elif self.interaction_state == "selecting_box":
            if self.drag_rect_id:
                self.video_canvas.delete(self.drag_rect_id)
            self.drag_rect_id = self.video_canvas.create_rectangle(cx, cy, cx, cy, outline="#2ecc71", width=2, dash=(2, 2))
            
        elif self.interaction_state == "selecting_color":
            # Click point: get color HSV
            if 0 <= rx < self.original_frame.shape[1] and 0 <= ry < self.original_frame.shape[0]:
                hsv_frame = cv2.cvtColor(self.original_frame, cv2.COLOR_BGR2HSV)
                pixel_hsv = hsv_frame[int(ry), int(rx)]
                h, s, v = int(pixel_hsv[0]), int(pixel_hsv[1]), int(pixel_hsv[2])
                
                self.target_hsv = (h, s, v)
                # Adaptive tolerance for HSV: tighter on Hue, looser on Saturation & Value
                self.lower_hsv = np.array([max(0, h - 12), max(50, s - 60), max(50, v - 60)])
                self.upper_hsv = np.array([min(180, h + 12), min(255, s + 60), min(255, v + 60)])
                
                # Create a small initial bounding box around the clicked point to bootstrap the tracker
                w_init, h_init = 30, 30
                self.tracked_box_real = (int(rx - w_init/2), int(ry - h_init/2), w_init, h_init)
                self.is_tracking = True
                
                self.trail_positions.clear()
                self.trail_speeds.clear()
                self.last_track_pos = (rx, ry)
                self.last_track_time = self.get_current_timestamp()

                self.interaction_state = "none"
                self.video_canvas.configure(cursor="")
                self.btn_select_object.configure(fg_color="#27ae60")
                self.redraw_frame()
                
    def on_mouse_drag(self, event):
        if self.original_frame is None or self.drag_start is None:
            return

        cx, cy = event.x, event.y

        if self.interaction_state == "calibrating":
            if self.drag_line_id:
                self.video_canvas.coords(self.drag_line_id, self.drag_start[0], self.drag_start[1], cx, cy)
                
        elif self.interaction_state == "selecting_box":
            if self.drag_rect_id:
                self.video_canvas.coords(self.drag_rect_id, self.drag_start[0], self.drag_start[1], cx, cy)

    def on_mouse_up(self, event):
        if self.original_frame is None or self.drag_start is None:
            return

        cx, cy = event.x, event.y
        rx = cx / self.scale_x
        ry = cy / self.scale_y

        if self.interaction_state == "calibrating":
            self.calib_start_canvas = self.drag_start
            self.calib_end_canvas = (cx, cy)
            self.calib_start_real = self.drag_start_real
            self.calib_end_real = (rx, ry)

            # Compute calibration scale
            try:
                real_len = float(self.entry_calib_dist.get())
                pixel_len = math.sqrt((rx - self.calib_start_real[0])**2 + (ry - self.calib_start_real[1])**2)
                
                if pixel_len > 5:
                    self.meters_per_pixel = real_len / pixel_len
                    # Update metrics display
                    pixels_per_meter = pixel_len / real_len
                    self.lbl_ratio_val.configure(text=f"{pixels_per_meter:.1f}")
                    self.lbl_calib_status.configure(text=f"Status: Calibrated", text_color="#2ecc71")
                else:
                    self.meters_per_pixel = None
                    self.lbl_ratio_val.configure(text="N/A")
                    self.lbl_calib_status.configure(text="Status: Too Short!", text_color="#e74c3c")
            except ValueError:
                messagebox.showerror("Error", "Please enter a valid number for real-world distance.")
                if self.drag_line_id:
                    self.video_canvas.delete(self.drag_line_id)
                    self.drag_line_id = None
            
            # Reset UI state
            self.interaction_state = "none"
            self.video_canvas.configure(cursor="")
            self.btn_draw_calib.configure(fg_color="#2980b9")
            self.redraw_frame()

        elif self.interaction_state == "selecting_box":
            x_min = min(self.drag_start_real[0], rx)
            y_min = min(self.drag_start_real[1], ry)
            w = abs(self.drag_start_real[0] - rx)
            h = abs(self.drag_start_real[1] - ry)

            if w > 5 and h > 5:
                # Clamp coordinates to original image size
                img_h, img_w = self.original_frame.shape[:2]
                x_min = max(0, min(x_min, img_w - 1))
                y_min = max(0, min(y_min, img_h - 1))
                w = min(w, img_w - x_min)
                h = min(h, img_h - y_min)

                self.tracked_box_real = (int(x_min), int(y_min), int(w), int(h))
                self.initialize_tracker_engine()
            else:
                self.tracked_box_real = None
                if self.drag_rect_id:
                    self.video_canvas.delete(self.drag_rect_id)
                    self.drag_rect_id = None
            
            # Reset UI state
            self.interaction_state = "none"
            self.video_canvas.configure(cursor="")
            self.btn_select_object.configure(fg_color="#27ae60")
            self.redraw_frame()

        self.drag_start = None

    def on_canvas_resize(self, event):
        self.redraw_frame()

    # ================= TRACKING ENGINE =================

    def initialize_tracker_engine(self):
        if self.original_frame is None or self.tracked_box_real is None:
            return

        box = self.tracked_box_real
        self.reset_tracker()

        # Initialize core OpenCV tracker
        try:
            if self.tracker_type == "CSRT":
                try: self.tracker = cv2.legacy.TrackerCSRT_create()
                except AttributeError: self.tracker = cv2.TrackerCSRT_create()
            elif self.tracker_type == "KCF":
                try: self.tracker = cv2.legacy.TrackerKCF_create()
                except AttributeError: self.tracker = cv2.TrackerKCF_create()
            elif self.tracker_type == "MIL":
                try: self.tracker = cv2.legacy.TrackerMIL_create()
                except AttributeError: self.tracker = cv2.TrackerMIL_create()
            
            # Start tracking
            self.tracker.init(self.original_frame, tuple(box))
            self.is_tracking = True
            
            self.trail_positions.clear()
            self.trail_speeds.clear()
            self.last_track_pos = (box[0] + box[2]/2, box[1] + box[3]/2)
            self.last_track_time = self.get_current_timestamp()
        except Exception as e:
            messagebox.showerror("Tracker Error", f"Could not initialize {self.tracker_type} tracker: {e}")
            self.is_tracking = False

    def reset_tracker(self):
        self.tracker = None
        self.is_tracking = False

    def reset_tracking_stats(self):
        self.reset_tracker()
        self.tracked_box_real = None
        self.target_hsv = None
        self.trail_positions.clear()
        self.trail_speeds.clear()
        self.speed_history.clear()
        self.max_speed = 0.0
        self.current_speed = 0.0
        self.displayed_speed = 0.0
        self.last_ui_update_time = 0.0
        self.lbl_speed_val.configure(text=f"0.0 {self.speed_unit}", text_color="#2ecc71")
        self.lbl_max_speed_val.configure(text=f"0.0 {self.speed_unit}", text_color="#e74c3c")
        self.redraw_frame()
        self.draw_telemetry_graph()

    # ================= MATH & PHYSICS LOGIC =================

    def get_current_timestamp(self):
        """Returns the frame time based on video FPS or system clock."""
        if self.video_path:
            # Video file: physics timestamps based on frames
            return self.current_frame_idx / self.fps
        else:
            # Live webcam: use system wall clock
            return time.time()

    def estimate_speed(self, new_center):
        if self.last_track_pos is None or self.meters_per_pixel is None:
            return 0.0

        t_now = self.get_current_timestamp()
        dt = t_now - self.last_track_time

        # Prevent division by zero or negative time (e.g. seeking backwards)
        if dt <= 0.0:
            return self.current_speed

        # Distance in pixels
        dx_px = new_center[0] - self.last_track_pos[0]
        dy_px = new_center[1] - self.last_track_pos[1]
        dist_px = math.sqrt(dx_px**2 + dy_px**2)

        # Distance in meters
        dist_m = dist_px * self.meters_per_pixel

        # Raw Speed (meters per second)
        raw_speed_mps = dist_m / dt

        # Convert to target unit
        if self.speed_unit == "km/h":
            raw_speed = raw_speed_mps * 3.6
        elif self.speed_unit == "mph":
            raw_speed = raw_speed_mps * 2.23694
        else: # m/s
            raw_speed = raw_speed_mps

        # Apply exponential moving average filter for smooth visualization
        alpha = self.slider_smooth.get()
        smooth_speed = alpha * raw_speed + (1 - alpha) * self.current_speed

        # Update tracking values
        self.last_track_pos = new_center
        self.last_track_time = t_now
        
        return smooth_speed

    # ================= RENDERING AND GRAPHING =================

    def draw_telemetry_graph(self):
        """Draws a beautiful real-time speed chart using simple Tkinter canvas line drawings."""
        canvas = self.graph_canvas
        canvas.delete("all")
        
        w = canvas.winfo_width()
        h = canvas.winfo_height()
        if w < 10 or h < 10:
            return

        # Colors & Padding
        bg_color = "#262626"
        grid_color = "#333333"
        line_color = "#00d2d3"
        text_color = "#888888"
        pad_x = 45
        pad_y = 15

        # Draw Grid Lines & Borders
        canvas.create_rectangle(pad_x, pad_y, w - 10, h - pad_y, outline="#444444", width=1)
        
        # Grid Y steps
        grid_steps = 4
        y_max = max(self.max_speed * 1.1, 10.0) # buffer ceiling, min 10 units
        
        for i in range(grid_steps + 1):
            y_val = i * (y_max / grid_steps)
            y_pos = h - pad_y - i * ((h - 2 * pad_y) / grid_steps)
            canvas.create_line(pad_x, y_pos, w - 10, y_pos, fill=grid_color)
            canvas.create_text(pad_x - 5, y_pos, text=f"{y_val:.0f}", fill=text_color, font=("Consolas", 8), anchor="e")

        # Labels
        canvas.create_text(w / 2, h - 5, text="Telemetry History (frames)", fill=text_color, font=("Arial", 8))
        canvas.create_text(10, h / 2, text=f"Speed ({self.speed_unit})", fill=text_color, font=("Arial", 8), angle=90)

        # Plot Speed Line
        history = self.speed_history[-100:]  # Keep last 100 points
        if len(history) < 2:
            return

        x_step = (w - pad_x - 10) / 99.0
        coords = []
        for idx, speed in enumerate(history):
            x = pad_x + idx * x_step
            # Normalize to axis
            y = h - pad_y - (speed / y_max) * (h - 2 * pad_y)
            coords.extend([x, y])

        if len(coords) >= 4:
            canvas.create_line(*coords, fill=line_color, width=2, smooth=True)

    def redraw_frame(self):
        if self.original_frame is None:
            return

        # Frame Dimensions
        img_h, img_w = self.original_frame.shape[:2]
        
        # Get canvas dimensions
        cw = self.video_canvas.winfo_width()
        ch = self.video_canvas.winfo_height()
        if cw < 10 or ch < 10:
            cw, ch = 800, 450 # Default safe fallback

        # Calculate best scaling factor to maintain aspect ratio
        scale = min(cw / img_w, ch / img_h)
        self.scale_x = scale
        self.scale_y = scale

        # Target display dimensions
        dw = int(img_w * scale)
        dh = int(img_h * scale)

        # Process frame annotations on a copy to preserve original frame source
        annotated_frame = self.original_frame.copy()

        # 1. Draw Bounding Box / Centroid
        if self.is_tracking and self.tracked_box_real:
            x, y, w, h = self.tracked_box_real
            cx, cy = int(x + w/2), int(y + h/2)
            
            # Glow / outline box
            cv2.rectangle(annotated_frame, (x, y), (x+w, y+h), (0, 0, 0), 4) # Black shadow
            cv2.rectangle(annotated_frame, (x, y), (x+w, y+h), (46, 204, 113), 2) # Green box
            cv2.circle(annotated_frame, (cx, cy), 4, (46, 204, 113), -1)

            # Floating HUD Text
            speed_text = f"{self.displayed_speed:.1f} {self.speed_unit}"
            # Render background text box
            font = cv2.FONT_HERSHEY_DUPLEX
            font_scale = 0.6
            thickness = 1
            (text_w, text_h), baseline = cv2.getTextSize(speed_text, font, font_scale, thickness)
            
            tx, ty = x, y - 10
            if ty < 25:
                ty = y + h + 20 # Show below if too close to top border
            
            cv2.rectangle(annotated_frame, (tx, ty - text_h - 4), (tx + text_w + 8, ty + baseline), (44, 62, 80), -1)
            cv2.rectangle(annotated_frame, (tx, ty - text_h - 4), (tx + text_w + 8, ty + baseline), (46, 204, 113), 1)
            cv2.putText(annotated_frame, speed_text, (tx + 4, ty - 2), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

        # 2. Draw Speed Trail Heatmap
        if len(self.trail_positions) > 1:
            for i in range(1, len(self.trail_positions)):
                pt1 = self.trail_positions[i-1]
                pt2 = self.trail_positions[i]
                speed = self.trail_speeds[i]
                
                # Dynamic speed trail color (Heatmap: Green -> Yellow -> Red)
                max_norm = max(self.max_speed, 1.0)
                speed_pct = min(speed / max_norm, 1.0)
                
                # RGB Interpolation: Green (0,255,0) -> Yellow (255,255,0) -> Red (255,0,0)
                if speed_pct < 0.5:
                    r = int(speed_pct * 2.0 * 255)
                    g = 255
                    b = 0
                else:
                    r = 255
                    g = int((1.0 - speed_pct) * 2.0 * 255)
                    b = 0

                thickness = int(1 + speed_pct * 4) # Thicker trail for higher speeds
                cv2.line(annotated_frame, 
                         (int(pt1[0]), int(pt1[1])), 
                         (int(pt2[0]), int(pt2[1])), 
                         (b, g, r), thickness, cv2.LINE_AA)

        # 3. Draw Calibration Line Reference
        if self.calib_start_real and self.calib_end_real:
            cv2.line(annotated_frame, 
                     (int(self.calib_start_real[0]), int(self.calib_start_real[1])), 
                     (int(self.calib_end_real[0]), int(self.calib_end_real[1])), 
                     (52, 152, 219), 2, cv2.LINE_AA) # Blue color
            
            cv2.circle(annotated_frame, (int(self.calib_start_real[0]), int(self.calib_start_real[1])), 4, (52, 152, 219), -1)
            cv2.circle(annotated_frame, (int(self.calib_end_real[0]), int(self.calib_end_real[1])), 4, (52, 152, 219), -1)
            
            # Label
            try:
                dist_str = f"{float(self.entry_calib_dist.get()):.2f} m"
                mid_x = int((self.calib_start_real[0] + self.calib_end_real[0]) / 2)
                mid_y = int((self.calib_start_real[1] + self.calib_end_real[1]) / 2) - 10
                cv2.putText(annotated_frame, dist_str, (mid_x, mid_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (52, 152, 219), 1, cv2.LINE_AA)
            except ValueError:
                pass

        # Convert BGR to RGB and resize using OpenCV first (very fast C++ implementation)
        resized_bgr = cv2.resize(annotated_frame, (dw, dh), interpolation=cv2.INTER_LINEAR)
        rgb_img = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_img)
        self.display_frame = ImageTk.PhotoImage(pil_img)

        # Render center-aligned on Canvas
        self.video_canvas.delete("img")
        offset_x = (cw - dw) // 2
        offset_y = (ch - dh) // 2
        
        self.video_canvas.create_image(offset_x, offset_y, image=self.display_frame, anchor="nw", tags="img")
        
        # Adjust scales to account for centering offset offset
        self.scale_x = scale
        self.scale_y = scale
        # Rebind active scales based on canvas click positions
        self.canvas_offset_x = offset_x
        self.canvas_offset_y = offset_y

    # Double click handler on Canvas
    def on_double_click(self, event):
        if self.original_frame is None:
            return

        # Pause playback
        self.is_playing = False
        self.btn_play_pause.configure(text="▶ Play")

        cx = event.x - getattr(self, 'canvas_offset_x', 0)
        cy = event.y - getattr(self, 'canvas_offset_y', 0)
        rx = cx / self.scale_x
        ry = cy / self.scale_y

        self.btn_draw_calib.configure(text="📏 Draw Calibration Line", fg_color="#2980b9") # Reset calib button

        if self.tracking_mode == "Color":
            # Direct color selection on double click
            if 0 <= rx < self.original_frame.shape[1] and 0 <= ry < self.original_frame.shape[0]:
                hsv_frame = cv2.cvtColor(self.original_frame, cv2.COLOR_BGR2HSV)
                pixel_hsv = hsv_frame[int(ry), int(rx)]
                h, s, v = int(pixel_hsv[0]), int(pixel_hsv[1]), int(pixel_hsv[2])
                self.target_hsv = (h, s, v)
                self.lower_hsv = np.array([max(0, h - 15), max(40, s - 60), max(40, v - 60)])
                self.upper_hsv = np.array([min(180, h + 15), min(255, s + 60), min(255, v + 60)])
                
                # Make a click box
                w_init, h_init = 24, 24
                self.tracked_box_real = (int(rx - w_init/2), int(ry - h_init/2), w_init, h_init)
                self.is_tracking = True
                
                self.trail_positions.clear()
                self.trail_speeds.clear()
                self.last_track_pos = (rx, ry)
                self.last_track_time = self.get_current_timestamp()
                
                self.interaction_state = "none"
                self.video_canvas.configure(cursor="")
                self.btn_select_object.configure(text="🎯 Color Track Active", fg_color="#2ecc71")
                self.redraw_frame()
        else:
            # Activate drawing box mode
            self.interaction_state = "selecting_box"
            self.video_canvas.configure(cursor="sizing")
            self.btn_select_object.configure(text="🎯 Drag box on video...", fg_color="#e67e22")

    # Override standard Canvas coordinates mappings
    def on_mouse_down(self, event):
        if self.original_frame is None: return
        cx = event.x - getattr(self, 'canvas_offset_x', 0)
        cy = event.y - getattr(self, 'canvas_offset_y', 0)
        rx = cx / self.scale_x
        ry = cy / self.scale_y
        self.drag_start = (event.x, event.y)
        self.drag_start_real = (rx, ry)
        
        if self.interaction_state == "calibrating":
            if self.drag_line_id: self.video_canvas.delete(self.drag_line_id)
            self.drag_line_id = self.video_canvas.create_line(event.x, event.y, event.x, event.y, fill="#e74c3c", width=3)
        elif self.interaction_state == "selecting_box":
            if self.drag_rect_id: self.video_canvas.delete(self.drag_rect_id)
            self.drag_rect_id = self.video_canvas.create_rectangle(event.x, event.y, event.x, event.y, outline="#2ecc71", width=2)
        elif self.interaction_state == "selecting_color":
            if 0 <= rx < self.original_frame.shape[1] and 0 <= ry < self.original_frame.shape[0]:
                hsv_frame = cv2.cvtColor(self.original_frame, cv2.COLOR_BGR2HSV)
                pixel_hsv = hsv_frame[int(ry), int(rx)]
                h, s, v = int(pixel_hsv[0]), int(pixel_hsv[1]), int(pixel_hsv[2])
                self.target_hsv = (h, s, v)
                self.lower_hsv = np.array([max(0, h - 15), max(40, s - 60), max(40, v - 60)])
                self.upper_hsv = np.array([min(180, h + 15), min(255, s + 60), min(255, v + 60)])
                
                # Make a click box
                w_init, h_init = 24, 24
                self.tracked_box_real = (int(rx - w_init/2), int(ry - h_init/2), w_init, h_init)
                self.is_tracking = True
                
                self.trail_positions.clear()
                self.trail_speeds.clear()
                self.last_track_pos = (rx, ry)
                self.last_track_time = self.get_current_timestamp()
                
                self.interaction_state = "none"
                self.video_canvas.configure(cursor="")
                self.btn_select_object.configure(text="🎯 Color Track Active", fg_color="#2ecc71")
                self.redraw_frame()

    def on_mouse_drag(self, event):
        if self.original_frame is None or self.drag_start is None: return
        if self.interaction_state == "calibrating":
            if self.drag_line_id: self.video_canvas.coords(self.drag_line_id, self.drag_start[0], self.drag_start[1], event.x, event.y)
        elif self.interaction_state == "selecting_box":
            if self.drag_rect_id: self.video_canvas.coords(self.drag_rect_id, self.drag_start[0], self.drag_start[1], event.x, event.y)

    def on_mouse_up(self, event):
        if self.original_frame is None or self.drag_start is None: return
        cx = event.x - getattr(self, 'canvas_offset_x', 0)
        cy = event.y - getattr(self, 'canvas_offset_y', 0)
        rx = cx / self.scale_x
        ry = cy / self.scale_y

        if self.interaction_state == "calibrating":
            self.calib_start_real = self.drag_start_real
            self.calib_end_real = (rx, ry)
            try:
                real_len = float(self.entry_calib_dist.get())
                pixel_len = math.sqrt((rx - self.calib_start_real[0])**2 + (ry - self.calib_start_real[1])**2)
                if pixel_len > 5:
                    self.meters_per_pixel = real_len / pixel_len
                    self.lbl_ratio_val.configure(text=f"{pixel_len/real_len:.1f}")
                    self.lbl_calib_status.configure(text="Status: Calibrated", text_color="#2ecc71")
                else:
                    self.meters_per_pixel = 0.005 # Fallback to default
                    self.lbl_ratio_val.configure(text="200.0")
                    self.lbl_calib_status.configure(text="Status: Default Scale (5mm/px)", text_color="#e67e22")
            except ValueError:
                messagebox.showerror("Error", "Please enter a valid distance.")
            
            if self.drag_line_id: self.video_canvas.delete(self.drag_line_id)
            self.interaction_state = "none"
            self.video_canvas.configure(cursor="")
            self.btn_draw_calib.configure(text="📏 Draw Calibration Line", fg_color="#2980b9")
            self.redraw_frame()

        elif self.interaction_state == "selecting_box":
            x_min = min(self.drag_start_real[0], rx)
            y_min = min(self.drag_start_real[1], ry)
            w = abs(self.drag_start_real[0] - rx)
            h = abs(self.drag_start_real[1] - ry)
            
            if w > 5 and h > 5:
                img_h, img_w = self.original_frame.shape[:2]
                x_min = max(0, min(x_min, img_w - 1))
                y_min = max(0, min(y_min, img_h - 1))
                w = min(w, img_w - x_min)
                h = min(h, img_h - y_min)
                self.tracked_box_real = (int(x_min), int(y_min), int(w), int(h))
                self.initialize_tracker_engine()
                btn_txt = "🎯 Box Track Active"
                btn_color = "#2ecc71"
            else:
                self.tracked_box_real = None
                btn_txt = "🎯 Double-click Video to Draw Box"
                btn_color = "#27ae60"
            
            if self.drag_rect_id: self.video_canvas.delete(self.drag_rect_id)
            self.interaction_state = "none"
            self.video_canvas.configure(cursor="")
            self.btn_select_object.configure(text=btn_txt, fg_color=btn_color)
            self.redraw_frame()
            
        self.drag_start = None

    # ================= PLAYBACK LOOP =================

    def load_video_dialog(self):
        file_path = filedialog.askopenfilename(
            title="Open Video File", 
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.webm")]
        )
        if file_path:
            self.video_path = file_path
            self.btn_webcam.configure(text="Use Webcam", fg_color="#2c3e50")
            self.reset_tracking_stats()
            self.init_video_capture(file_path)

    def start_webcam(self):
        self.video_path = None
        self.reset_tracking_stats()
        self.btn_webcam.configure(text="🟢 Live Active", fg_color="#27ae60")
        self.init_video_capture(0)

    def init_video_capture(self, source):
        if self.cap is not None:
            self.cap.release()
            
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Could not open video source.")
            return

        if source == 0:
            # Webcam configuration
            self.fps = 30.0
            self.total_frames = 0
            self.current_frame_idx = 0
            self.timeline_slider.configure(state="disabled")
            self.frame_delay = 33
        else:
            # File configuration
            self.fps = self.cap.get(cv2.CAP_PROP_FPS)
            if self.fps <= 0:
                self.fps = 30.0
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.current_frame_idx = 0
            
            # Setup timeline slider
            self.timeline_slider.configure(state="normal", to=self.total_frames - 1)
            self.timeline_slider.set(0)
            self.frame_delay = int(1000 / self.fps)

        # Read first frame
        ret, frame = self.cap.read()
        if ret:
            self.original_frame = frame
            self.redraw_frame()
        
        self.is_playing = False
        self.btn_play_pause.configure(text="▶ Play")

    def toggle_play_pause(self):
        if self.cap is None:
            return
        self.is_playing = not self.is_playing
        self.btn_play_pause.configure(text="⏸ Pause" if self.is_playing else "▶ Play")

    def step_one_frame(self):
        if self.cap is None:
            return
        self.is_playing = False
        self.btn_play_pause.configure(text="▶ Play")
        self.advance_single_frame()

    def on_timeline_slide(self, val):
        if self.cap is None or not self.video_path:
            return
        frame_idx = int(float(val))
        if frame_idx != self.current_frame_idx:
            self.current_frame_idx = frame_idx
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = self.cap.read()
            if ret:
                self.original_frame = frame
                self.redraw_frame()

    def advance_single_frame(self):
        if self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            # Video ended, loop around if video file
            if self.video_path:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.current_frame_idx = 0
                ret, frame = self.cap.read()
                if not ret:
                    self.is_playing = False
                    self.btn_play_pause.configure(text="▶ Play")
                    return
            else:
                # Live stream disconnected
                self.is_playing = False
                self.btn_play_pause.configure(text="▶ Play")
                return

        self.original_frame = frame
        
        # Advance frame index
        if self.video_path:
            self.current_frame_idx = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            self.timeline_slider.set(self.current_frame_idx)
        else:
            self.current_frame_idx += 1

        # Track and update calculations
        if self.is_tracking:
            self.process_tracking_step()

        self.redraw_frame()

    def process_tracking_step(self):
        if self.original_frame is None or not self.is_tracking:
            return

        h_img, w_img = self.original_frame.shape[:2]

        if self.tracking_mode == "Box" and self.tracker:
            # Bounding Box Tracker
            success, box = self.tracker.update(self.original_frame)
            if success:
                self.tracked_box_real = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
                # Calculate center
                cx = box[0] + box[2] / 2
                cy = box[1] + box[3] / 2
                
                # Estimate speed
                speed = self.estimate_speed((cx, cy))
                self.current_speed = speed
                
                # Update metrics
                if speed > self.max_speed:
                    self.max_speed = speed
                
                self.trail_positions.append((cx, cy))
                self.trail_speeds.append(speed)
                self.speed_history.append(speed)
            else:
                # Tracking failed
                self.is_tracking = False
                self.current_speed = 0.0

        elif self.tracking_mode == "Color" and self.target_hsv is not None:
            # HSV Color tracker (ball/object tracking)
            # Local Search Window: speeds up and makes color tracking highly robust
            x, y, w, h = self.tracked_box_real
            cx, cy = x + w/2, y + h/2
            
            # Create a localized search window (4.0x the size of the tracked box, minimum 180px)
            win_w = max(int(w * 4.0), 180)
            win_h = max(int(h * 4.0), 180)
            
            # Crop bounds
            x_start = max(0, int(cx - win_w/2))
            y_start = max(0, int(cy - win_h/2))
            x_end = min(w_img, int(cx + win_w/2))
            y_end = min(h_img, int(cy + win_h/2))
            
            roi = self.original_frame[y_start:y_end, x_start:x_end]
            if roi.size > 0:
                hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                mask = cv2.inRange(hsv_roi, self.lower_hsv, self.upper_hsv)
                
                # Clean up mask
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                if contours:
                    # Select the best contour based on distance and size similarity
                    best_contour = None
                    min_score = float('inf')
                    
                    prev_cx = cx
                    prev_cy = cy
                    prev_area = w * h
                    
                    for cnt in contours:
                        area = cv2.contourArea(cnt)
                        if area < 15:  # Skip tiny noise
                            continue
                            
                        rx, ry, rw, rh = cv2.boundingRect(cnt)
                        # Center of candidate in original frame scale
                        cnt_cx = x_start + rx + rw/2
                        cnt_cy = y_start + ry + rh/2
                        
                        # Distance penalty
                        dist = math.sqrt((cnt_cx - prev_cx)**2 + (cnt_cy - prev_cy)**2)
                        
                        # Size change penalty
                        if prev_area > 0 and area > 0:
                            area_ratio = max(area / prev_area, prev_area / area)
                        else:
                            area_ratio = 1.0
                            
                        # Balance proximity and area stability
                        score = dist + 15.0 * area_ratio
                        
                        if score < min_score:
                            min_score = score
                            best_contour = cnt

                    if best_contour is not None:
                        rx, ry, rw, rh = cv2.boundingRect(best_contour)
                        
                        # Map ROI coordinates back to full image coordinates
                        orig_x = x_start + rx
                        orig_y = y_start + ry
                        
                        self.tracked_box_real = (orig_x, orig_y, rw, rh)
                        new_cx = orig_x + rw/2
                        new_cy = orig_y + rh/2
                        
                        # Estimate speed
                        speed = self.estimate_speed((new_cx, new_cy))
                        self.current_speed = speed
                        
                        if speed > self.max_speed:
                            self.max_speed = speed
                            
                        self.trail_positions.append((new_cx, new_cy))
                        self.trail_speeds.append(speed)
                        self.speed_history.append(speed)
                    else:
                        self.is_tracking = False
                        self.current_speed = 0.0
                else:
                    self.is_tracking = False
                    self.current_speed = 0.0
            else:
                self.is_tracking = False
                self.current_speed = 0.0

        # Update HUD Metrics labels at a human-readable rate (every 250ms)
        t_now = time.time()
        if t_now - self.last_ui_update_time > 0.25:
            self.displayed_speed = self.current_speed
            self.lbl_speed_val.configure(text=f"{self.displayed_speed:.1f} {self.speed_unit}")
            self.lbl_max_speed_val.configure(text=f"{self.max_speed:.1f} {self.speed_unit}")
            self.last_ui_update_time = t_now
        
        # Redraw graph
        self.draw_telemetry_graph()

    def video_processing_step(self):
        """Standard Tkinter after main loop step. Ensures GUI compatibility and smooth frame rate."""
        if not self.update_loop_active:
            return

        if self.is_playing:
            start_time = time.time()
            self.advance_single_frame()
            # Calculate execution duration to adjust the scheduling loop
            elapsed = int((time.time() - start_time) * 1000)
            delay = max(5, self.frame_delay - elapsed)
        else:
            delay = 33 # 30 FPS idling loop

        self.after(delay, self.video_processing_step)

    def destroy(self):
        self.update_loop_active = False
        if self.cap is not None:
            self.cap.release()
        super().destroy()

if __name__ == "__main__":
    app = SpeedTrackerApp()
    app.protocol("WM_DELETE_WINDOW", app.destroy)
    app.mainloop()
