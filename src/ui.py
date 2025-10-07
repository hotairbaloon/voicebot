from PyQt6 import QtWidgets, QtCore, QtGui
import sys
import traceback
import os
import re
import ast
import sounddevice as sd

try:
    from listen_and_predict import (
        record_audio,
        transcribe_audio,
        predict_command,
        run_command,
        DURATION as DEFAULT_DURATION,
        SAMPLE_RATE as DEFAULT_SAMPLE_RATE,
        AUDIO_FILE,
        command_map,
    )
except Exception as e:
    print("listen_and_predict import hatası:", e)
    raise


class Worker(QtCore.QThread):
    log = QtCore.pyqtSignal(str)
    transcribed = QtCore.pyqtSignal(str)
    predicted = QtCore.pyqtSignal(str)
    finished_ok = QtCore.pyqtSignal()

    def __init__(self, duration, samplerate, input_device, dry_run):
        super().__init__()
        self.duration = duration
        self.samplerate = samplerate
        self.input_device = input_device
        self.dry_run = dry_run

    def run(self):
        try:
            if self.input_device is not None:
                sd.default.device = (self.input_device, None)
                self.log.emit(f"Mikrofon cihazı: {self.input_device}")

            self.log.emit("Kayıt başlıyor...")
            record_audio(AUDIO_FILE, self.duration, self.samplerate)
            self.log.emit(f"Kayıt bitti → {AUDIO_FILE}")

            self.log.emit("Whisper ile çözümleme başlıyor...")
            text = transcribe_audio(AUDIO_FILE)
            self.transcribed.emit(text)
            self.log.emit("Transkripsiyon tamamlandı.")

            self.log.emit("Komut tahmini başlıyor...")
            pred = predict_command(text)
            self.predicted.emit(pred)
            self.log.emit("Komut tahmini tamamlandı.")

            if not self.dry_run:
                self.log.emit("Komut çalıştırılıyor...")
                safe_run(pred, self.log)
                self.log.emit("Komut çalıştırma bitti.")
            else:
                self.log.emit("Dry‑run: Komut çalıştırılmadı.")
        except Exception as e:
            self.log.emit("Hata: " + str(e))
            self.log.emit(traceback.format_exc())
        finally:
            try:
                if os.path.exists(AUDIO_FILE):
                    os.remove(AUDIO_FILE)
                    self.log.emit("Geçici ses dosyası silindi.")
            except Exception:
                pass
            self.finished_ok.emit()


def parse_predicted(predicted: str):
    """
    "open_browser('https://example.com')" benzeri çıktıyı güvenli şekilde ayrıştır.
    Dönen: (func_name, args_list)
    """
    m = re.search(r"^(\w+)\((.*)\)$", predicted.strip())
    if not m:
        raise ValueError("Komut formatı beklenen şekilde değil")
    func = m.group(1)
    args_str = m.group(2).strip()
    if not args_str:
        return func, []
    # ast.literal_eval ile liste hâline çevir
    try:
        args = ast.literal_eval("[" + args_str + "]")
    except Exception as e:
        raise ValueError(f"Argüman ayrıştırılamadı: {e}")
    if not isinstance(args, list):
        raise ValueError("Argümanlar listeye çevrilemedi")
    return func, args


def safe_run(predicted: str, log_signal=None):
    func, args = parse_predicted(predicted)
    if func not in command_map:
        raise ValueError(f"Tanımsız komut: {func}")
    if log_signal:
        log_signal.emit(f"Çalıştırılacak: {func}({', '.join(map(repr, args))})")
    # Orijinal çalıştırıcıyı kullan
    run_command(f"{func}({', '.join(map(repr, args))})")


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🎤 Voice Command Assistant • Premium UI")
        self.resize(1280, 720)
        self.setMinimumSize(1000, 600)

        # Modern window styling with transparency
        self.setWindowIcon(
            self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_ComputerIcon)
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, False)
        
        # Ana pencere için gelişmiş arka plan efekti
        self.setStyleSheet("""
            QMainWindow {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, 
                    stop:0 #1a1a2e, stop:0.5 #16213e, stop:1 #0f3460);
            }
        """)

        # Status tracking
        self.is_recording = False
        self.is_processing = False

        # Premium widgets with advanced styling
        self.device_combo = QtWidgets.QComboBox()
        self.device_combo.setMinimumHeight(45)
        self.device_combo.setStyleSheet(
            """
            QComboBox {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #3A3A3A, stop:1 #2A2A2A);
                border: 2px solid #4A4A4A;
                border-radius: 12px;
                color: #E0E0E0;
                font-size: 15px;
                font-weight: 500;
                padding: 10px 15px;
                min-height: 25px;
            }
            QComboBox:hover {
                border-color: #4CAF50;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #4A4A4A, stop:1 #3A3A3A);
                box-shadow: 0 0 10px rgba(76, 175, 80, 0.3);
            }
            QComboBox:focus {
                border-color: #4CAF50;
                box-shadow: 0 0 15px rgba(76, 175, 80, 0.5);
            }
            QComboBox::drop-down {
                border: none;
                width: 30px;
                background: transparent;
            }
            QComboBox::down-arrow {
                image: none;
                border-left: 7px solid transparent;
                border-right: 7px solid transparent;
                border-top: 7px solid #E0E0E0;
                margin-right: 10px;
            }
            QComboBox QAbstractItemView {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #2A2A2A, stop:1 #1A1A1A);
                border: 2px solid #4CAF50;
                border-radius: 10px;
                selection-background-color: #4CAF50;
                color: #E0E0E0;
                padding: 8px;
                font-size: 14px;
            }
        """
        )
        self._populate_devices()

        self.duration_spin = QtWidgets.QSpinBox()
        self.duration_spin.setRange(1, 60)
        self.duration_spin.setValue(int(DEFAULT_DURATION))
        self.duration_spin.setSuffix(" saniye")
        self.duration_spin.setMinimumHeight(45)
        self.duration_spin.setStyleSheet(
            """
            QSpinBox {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #3A3A3A, stop:1 #2A2A2A);
                border: 2px solid #4A4A4A;
                border-radius: 12px;
                color: #E0E0E0;
                font-size: 15px;
                font-weight: 500;
                padding: 10px 15px;
                min-height: 25px;
            }
            QSpinBox:hover {
                border-color: #4CAF50;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #4A4A4A, stop:1 #3A3A3A);
                box-shadow: 0 0 10px rgba(76, 175, 80, 0.3);
            }
            QSpinBox:focus {
                border-color: #4CAF50;
                box-shadow: 0 0 15px rgba(76, 175, 80, 0.5);
            }
            QSpinBox::up-button, QSpinBox::down-button {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #4A4A4A, stop:1 #3A3A3A);
                border: none;
                border-radius: 8px;
                width: 28px;
                margin: 3px;
            }
            QSpinBox::up-button:hover, QSpinBox::down-button:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #4CAF50, stop:1 #45A049);
            }
            QSpinBox::up-arrow, QSpinBox::down-arrow {
                border-left: 5px solid transparent;
                border-right: 5px solid transparent;
                border-bottom: 5px solid #E0E0E0;
                width: 0;
                height: 0;
            }
            QSpinBox::down-arrow {
                border-bottom: none;
                border-top: 5px solid #E0E0E0;
            }
        """
        )

        self.sr_spin = QtWidgets.QSpinBox()
        self.sr_spin.setRange(8000, 48000)
        self.sr_spin.setSingleStep(1000)
        self.sr_spin.setValue(int(DEFAULT_SAMPLE_RATE))
        self.sr_spin.setMinimumHeight(45)
        self.sr_spin.setStyleSheet(
            """
            QSpinBox {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #3A3A3A, stop:1 #2A2A2A);
                border: 2px solid #4A4A4A;
                border-radius: 12px;
                color: #E0E0E0;
                font-size: 15px;
                font-weight: 500;
                padding: 10px 15px;
                min-height: 25px;
            }
            QSpinBox:hover {
                border-color: #4CAF50;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #4A4A4A, stop:1 #3A3A3A);
                box-shadow: 0 0 10px rgba(76, 175, 80, 0.3);
            }
            QSpinBox:focus {
                border-color: #4CAF50;
                box-shadow: 0 0 15px rgba(76, 175, 80, 0.5);
            }
            QSpinBox::up-button, QSpinBox::down-button {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #4A4A4A, stop:1 #3A3A3A);
                border: none;
                border-radius: 8px;
                width: 28px;
                margin: 3px;
            }
            QSpinBox::up-button:hover, QSpinBox::down-button:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #4CAF50, stop:1 #45A049);
            }
            QSpinBox::up-arrow, QSpinBox::down-arrow {
                border-left: 5px solid transparent;
                border-right: 5px solid transparent;
                border-bottom: 5px solid #E0E0E0;
                width: 0;
                height: 0;
            }
            QSpinBox::down-arrow {
                border-bottom: none;
                border-top: 5px solid #E0E0E0;
            }
        """
        )

        self.dry_run_chk = QtWidgets.QCheckBox("🛡️ Güvenli Mod (Dry-run)")
        self.dry_run_chk.setChecked(True)
        self.dry_run_chk.setStyleSheet(
            """
            QCheckBox {
                font-weight: bold;
                color: #4CAF50;
                font-size: 14px;
                spacing: 8px;
            }
            QCheckBox::indicator {
                width: 20px;
                height: 20px;
                border: 2px solid #4CAF50;
                border-radius: 4px;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #2A2A2A, stop:1 #1A1A1A);
            }
            QCheckBox::indicator:checked {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #4CAF50, stop:1 #45A049);
                image: none;
            }
            QCheckBox::indicator:checked:after {
                content: "✓";
                color: white;
                font-weight: bold;
            }
            QCheckBox:hover {
                color: #66BB6A;
            }
        """
        )

        self.allowed_list = QtWidgets.QListWidget()
        self.allowed_list.addItems(sorted(command_map.keys()))
        self.allowed_list.setMaximumHeight(150)
        self.allowed_list.setStyleSheet(
            """
            QListWidget {
                border: 2px solid #3A3A3A;
                border-radius: 8px;
                background-color: #2A2A2A;
                padding: 5px;
            }
            QListWidget::item {
                padding: 8px;
                border-radius: 4px;
                margin: 2px;
            }
            QListWidget::item:selected {
                background-color: #4CAF50;
                color: white;
            }
        """
        )


        self.listen_exec_btn = QtWidgets.QPushButton("⚡ Dinle ve ÇALIŞTIR")
        self.listen_exec_btn.setMinimumHeight(55)
        self.listen_exec_btn.setFixedWidth(200)  # Sabit genişlik
        self.listen_exec_btn.setStyleSheet(
            """
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #FF5722, stop:1 #E64A19);
                color: white;
                border: 2px solid #E64A19;
                border-radius: 15px;
                font-weight: bold;
                font-size: 16px;
                padding: 15px 25px;
                min-height: 25px;
                max-width: 200px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #E64A19, stop:1 #D84315);
                border-color: #D84315;
                box-shadow: 0 0 20px rgba(255, 87, 34, 0.4);
            }
            QPushButton:pressed {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #D84315, stop:1 #BF360C);
                border-color: #BF360C;
            }
            QPushButton:disabled {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #666666, stop:1 #555555);
                border-color: #555555;
                color: #999999;
            }
        """
        )

        self.cancel_btn = QtWidgets.QPushButton("❌ İptal")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setMinimumHeight(55)
        self.cancel_btn.setFixedWidth(150)  # Sabit genişlik
        self.cancel_btn.setStyleSheet(
            """
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #757575, stop:1 #616161);
                color: white;
                border: 2px solid #616161;
                border-radius: 15px;
                font-weight: bold;
                font-size: 16px;
                padding: 15px 25px;
                min-height: 25px;
                max-width: 150px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #616161, stop:1 #424242);
                border-color: #424242;
                box-shadow: 0 0 20px rgba(117, 117, 117, 0.4);
            }
            QPushButton:pressed {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #424242, stop:1 #212121);
                border-color: #212121;
            }
            QPushButton:disabled {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #666666, stop:1 #555555);
                border-color: #555555;
                color: #999999;
            }
        """
        )

        # Premium progress bar with gradient and glow effect
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setMinimumHeight(30)
        self.progress_bar.setStyleSheet(
            """
            QProgressBar {
                border: 2px solid #4A4A4A;
                border-radius: 15px;
                text-align: center;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #2A2A2A, stop:1 #1A1A1A);
                color: white;
                font-weight: bold;
                font-size: 14px;
                padding: 5px;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #4CAF50, stop:1 #45A049);
                border-radius: 12px;
                margin: 2px;
            }
        """
        )


        self.transcript = QtWidgets.QPlainTextEdit()
        self.transcript.setPlaceholderText(
            "🎤 Transkripsiyon metni burada görünecek..."
        )
        self.transcript.setReadOnly(True)
        self.transcript.setStyleSheet(
            """
            QPlainTextEdit {
                border: 2px solid #4A4A4A;
                border-radius: 15px;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #2A2A2A, stop:1 #1A1A1A);
                color: #E0E0E0;
                font-family: 'Consolas', 'Monaco', monospace;
                font-size: 15px;
                padding: 18px;
                line-height: 1.5;
            }
            QPlainTextEdit:focus {
                border-color: #4CAF50;
                box-shadow: 0 0 15px rgba(76, 175, 80, 0.3);
            }
        """
        )

        self.prediction = QtWidgets.QLineEdit()
        self.prediction.setPlaceholderText(
            "🤖 Tahmin edilen komut: örn. open_browser('https://...')"
        )
        self.prediction.setMinimumHeight(50)
        self.prediction.setStyleSheet(
            """
            QLineEdit {
                border: 2px solid #4A4A4A;
                border-radius: 15px;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #2A2A2A, stop:1 #1A1A1A);
                color: #E0E0E0;
                font-family: 'Consolas', 'Monaco', monospace;
                font-size: 15px;
                font-weight: 500;
                padding: 15px 18px;
                min-height: 25px;
            }
            QLineEdit:focus {
                border-color: #4CAF50;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #3A3A3A, stop:1 #2A2A2A);
                box-shadow: 0 0 15px rgba(76, 175, 80, 0.3);
            }
        """
        )

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setStyleSheet(
            """
            QPlainTextEdit {
                border: 2px solid #4A4A4A;
                border-radius: 15px;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #1A1A1A, stop:1 #0A0A0A);
                color: #B0B0B0;
                font-family: 'Consolas', 'Monaco', monospace;
                font-size: 13px;
                padding: 15px;
                line-height: 1.4;
            }
        """
        )

        # Premium layout with glassmorphism effects
        form = QtWidgets.QFormLayout()
        form.setSpacing(25)
        form.setContentsMargins(30, 30, 30, 30)

        # Açıklayıcı başlık
        form.addRow(self._create_description("🎛️ Ses Kayıt Ayarları"))
        
        # Form labels with premium styling
        form.addRow(self._create_label("🎤 Mikrofon Cihazı Seçimi"), self.device_combo)
        form.addRow(self._create_description("Giriş cihazı - Hangi mikrofonu kullanacağınızı seçin"))
        
        form.addRow(self._create_label("⏱️ Ses Kayıt Süresi (saniye)"), self.duration_spin)
        form.addRow(self._create_description("Kayıt uzunluğu - Ne kadar süre ses kaydedilecek"))
        
        form.addRow(self._create_label("🔊 Ses Kalitesi (Hz)"), self.sr_spin)
        form.addRow(self._create_description("Örnekleme hızı - Daha yüksek değer = daha iyi kalite"))
        
        form.addRow("", self.dry_run_chk)
        form.addRow(self._create_description("Güvenlik - Komutları test etmek için etkinleştirin"))

        left = QtWidgets.QWidget()
        left.setLayout(form)
        left.setStyleSheet(
            """
            QWidget {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 rgba(42, 42, 42, 0.9), stop:1 rgba(26, 26, 26, 0.95));
                border: 2px solid rgba(76, 175, 80, 0.3);
                border-radius: 20px;
                margin: 10px;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
            }
        """
        )

        # Premium button layout
        btns = QtWidgets.QHBoxLayout()
        btns.setSpacing(20)
        btns.addWidget(self.listen_exec_btn)
        btns.addWidget(self.cancel_btn)

        # Progress bar layout with premium styling
        progress_layout = QtWidgets.QVBoxLayout()
        progress_layout.addWidget(self.progress_bar)

        center = QtWidgets.QWidget()
        center_layout = QtWidgets.QVBoxLayout(center)
        center_layout.setSpacing(25)
        center_layout.setContentsMargins(30, 30, 30, 30)
        center_layout.addLayout(btns)
        center_layout.addLayout(progress_layout)
        center_layout.addWidget(self._create_label("📝 Transkripsiyon"))
        center_layout.addWidget(self.transcript)
        center_layout.addWidget(self._create_label("🤖 Model Çıktısı"))
        center_layout.addWidget(self.prediction)

        # Apply glassmorphism to center panel
        center.setStyleSheet(
            """
            QWidget {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 rgba(42, 42, 42, 0.9), stop:1 rgba(26, 26, 26, 0.95));
                border: 2px solid rgba(76, 175, 80, 0.3);
                border-radius: 20px;
                margin: 10px;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
            }
        """
        )

        right = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right)
        right_layout.setSpacing(25)
        right_layout.setContentsMargins(30, 30, 30, 30)
        right_layout.addWidget(self._create_label("✅ İzinli Komutlar"))
        right_layout.addWidget(self.allowed_list)
        right_layout.addWidget(self._create_label("📋 Sistem Logları"))
        right_layout.addWidget(self.log)

        # Apply glassmorphism to right panel
        right.setStyleSheet(
            """
            QWidget {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 rgba(42, 42, 42, 0.9), stop:1 rgba(26, 26, 26, 0.95));
                border: 2px solid rgba(76, 175, 80, 0.3);
                border-radius: 20px;
                margin: 10px;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
            }
        """
        )

        # Modern splitter with fixed proportions
        splitter = QtWidgets.QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(center)
        splitter.addWidget(right)
        
        # Sabit genişlikler ayarla
        left.setFixedWidth(300)
        center.setFixedWidth(600)
        right.setFixedWidth(300)
        
        # Splitter'ı sabit boyutlarda tut
        splitter.setChildrenCollapsible(False)
        splitter.setStyleSheet(
            """
            QSplitter::handle {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #4A4A4A, stop:1 #3A3A3A);
                width: 4px;
                border-radius: 2px;
                margin: 5px;
            }
            QSplitter::handle:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #4CAF50, stop:1 #45A049);
                box-shadow: 0 0 10px rgba(76, 175, 80, 0.5);
            }
        """
        )

        self.setCentralWidget(splitter)

        # Signals
        self.listen_exec_btn.clicked.connect(lambda: self._start(dry_run=False))
        self.cancel_btn.clicked.connect(self._cancel)

        self.worker = None

    def _create_label(self, text):
        """Modern label oluşturur"""
        label = QtWidgets.QLabel(text)
        label.setStyleSheet(
            """
            QLabel {
                color: #E0E0E0;
                font-weight: bold;
                font-size: 16px;
                padding: 8px;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 rgba(76, 175, 80, 0.1), stop:1 rgba(76, 175, 80, 0.05));
                border-radius: 8px;
                border: 1px solid rgba(76, 175, 80, 0.3);
            }
        """
        )
        return label

    def _create_description(self, text):
        """Açıklayıcı metin oluşturur"""
        label = QtWidgets.QLabel(text)
        label.setStyleSheet(
            """
            QLabel {
                color: #B0B0B0;
                font-weight: normal;
                font-size: 12px;
                padding: 4px 8px;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 rgba(42, 42, 42, 0.3), stop:1 rgba(26, 26, 26, 0.5));
                border-radius: 6px;
                border: 1px solid rgba(74, 74, 74, 0.2);
                margin: 2px;
            }
        """
        )
        return label

    def _populate_devices(self):
        self.device_combo.addItem("Varsayılan", userData=None)
        try:
            devices = sd.query_devices()
            for idx, dev in enumerate(devices):
                if dev.get("max_input_channels", 0) > 0:
                    name = f"{idx}: {dev['name']}"
                    self.device_combo.addItem(name, userData=idx)
        except Exception as e:
            pass

    def _start(self, dry_run: bool):
        if self.worker and self.worker.isRunning():
            return
        duration = self.duration_spin.value()
        sr = self.sr_spin.value()
        dev = self.device_combo.currentData()
        self.log.clear()
        self._append_log(f"🚀 Başlatıldı → duration={duration}s, sr={sr}, device={dev}")


        # Progress bar'ı göster ve animasyon başlat
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # Indeterminate progress
        self.progress_bar.setFormat("🎤 Kayıt başlıyor...")

        self.worker = Worker(duration, sr, dev, dry_run)
        self.worker.log.connect(self._append_log)
        self.worker.transcribed.connect(self._set_transcript)
        self.worker.predicted.connect(self._set_predicted)
        self.worker.finished_ok.connect(self._finished)
        self.listen_exec_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.worker.start()

    def _cancel(self):
        if self.worker and self.worker.isRunning():
            self._append_log("⏹️ İptal isteniyor… (mevcut adım tamamlandığında durur)")
            self.worker.requestInterruption()

    def _finished(self):
        self.listen_exec_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setVisible(False)


        self._append_log("✅ İşlem tamamlandı!")



    def _append_log(self, msg: str):
        self.log.appendPlainText(msg)
        # Auto-scroll to bottom
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def _set_transcript(self, text: str):
        self.transcript.setPlainText(text)
        # Auto-scroll to bottom
        self.transcript.verticalScrollBar().setValue(
            self.transcript.verticalScrollBar().maximum()
        )

        # Progress bar güncelle
        self.progress_bar.setFormat("🤖 AI analiz ediyor...")

    def _set_predicted(self, pred: str):
        self.prediction.setText(pred)


        # Progress bar güncelle
        self.progress_bar.setFormat("⚡ Komut hazırlanıyor...")

        # Highlight the prediction field briefly
        self.prediction.setStyleSheet(
            """
            QLineEdit {
                border: 2px solid #4CAF50;
                border-radius: 12px;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 #4CAF50, stop:1 #45A049);
                color: white;
                font-family: 'Consolas', 'Monaco', monospace;
                font-size: 14px;
                font-weight: bold;
                padding: 12px 15px;
                min-height: 20px;
            }
        """
        )
        # Reset style after 2 seconds
        QtCore.QTimer.singleShot(2000, self._reset_prediction_style)

    def _reset_prediction_style(self):
        self.prediction.setStyleSheet(
            """
            QLineEdit {
                border: 2px solid #3A3A3A;
                border-radius: 8px;
                background-color: #2A2A2A;
                color: #E0E0E0;
                font-family: 'Consolas', 'Monaco', monospace;
                font-size: 13px;
                padding: 8px;
            }
            QLineEdit:focus {
                border-color: #4CAF50;
            }
        """
        )


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("Voice Command Assistant")
    app.setApplicationVersion("3.0 Premium")
    app.setOrganizationName("Premium UI Studio")

    # Premium koyu tema
    app.setStyle("Fusion")
    palette = QtGui.QPalette()

    # Premium dark color scheme with better contrast
    palette.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor(28, 32, 38))
    palette.setColor(QtGui.QPalette.ColorRole.WindowText, QtGui.QColor(245, 245, 245))
    palette.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor(20, 24, 30))
    palette.setColor(QtGui.QPalette.ColorRole.AlternateBase, QtGui.QColor(35, 39, 45))
    palette.setColor(QtGui.QPalette.ColorRole.ToolTipBase, QtGui.QColor(35, 39, 45))
    palette.setColor(QtGui.QPalette.ColorRole.ToolTipText, QtGui.QColor(245, 245, 245))
    palette.setColor(QtGui.QPalette.ColorRole.Text, QtGui.QColor(245, 245, 245))
    palette.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor(40, 44, 50))
    palette.setColor(QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor(245, 245, 245))
    palette.setColor(QtGui.QPalette.ColorRole.BrightText, QtGui.QColor(255, 0, 0))
    palette.setColor(QtGui.QPalette.ColorRole.Link, QtGui.QColor(76, 175, 80))
    palette.setColor(QtGui.QPalette.ColorRole.Highlight, QtGui.QColor(76, 175, 80))
    palette.setColor(
        QtGui.QPalette.ColorRole.HighlightedText, QtGui.QColor(255, 255, 255)
    )

    app.setPalette(palette)

    # Global stylesheet for better consistency
    app.setStyleSheet(
        """
        QToolTip {
            color: #ffffff;
            background-color: #2b2b2b;
            border: 1px solid #767676;
            border-radius: 4px;
            padding: 5px;
        }
        QComboBox {
            border: 2px solid #3A3A3A;
            border-radius: 6px;
            background-color: #2A2A2A;
            color: #E0E0E0;
            padding: 5px;
            min-height: 20px;
        }
        QComboBox:hover {
            border-color: #4CAF50;
        }
        QComboBox::drop-down {
            border: none;
            width: 20px;
        }
        QComboBox::down-arrow {
            image: none;
            border-left: 5px solid transparent;
            border-right: 5px solid transparent;
            border-top: 5px solid #E0E0E0;
            margin-right: 5px;
        }
        QSpinBox {
            border: 2px solid #3A3A3A;
            border-radius: 6px;
            background-color: #2A2A2A;
            color: #E0E0E0;
            padding: 5px;
            min-height: 20px;
        }
        QSpinBox:hover {
            border-color: #4CAF50;
        }
        QSpinBox::up-button, QSpinBox::down-button {
            background-color: #3A3A3A;
            border: none;
            width: 20px;
        }
        QSpinBox::up-button:hover, QSpinBox::down-button:hover {
            background-color: #4CAF50;
        }
    """
    )

    w = MainWindow()
    
    # Pencereyi ekranın merkezine konumlandır
    screen = app.primaryScreen().geometry()
    x = (screen.width() - w.width()) // 2
    y = (screen.height() - w.height()) // 2
    w.move(x, y)
    
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
