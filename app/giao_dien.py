"""Bảng màu sáng và kích cỡ điều khiển của GCD-Predict."""


def kieu_hien_thi(co: int) -> str:
    return """
    QWidget { font-family: "Segoe UI"; font-size: %(co)dpx; color: #162e46;
              selection-background-color: #145cac; selection-color: white; }
    QMainWindow, QWidget#trungTam, QStatusBar { background: #eef3f9; }
    QStatusBar { color: #405d74; border-top: 1px solid #d5e0eb; }
    QLabel#tenApp { font-size: %(lon)dpx; font-weight: bold; color: #0b4f8a; }
    QLabel#phuDe { color: #4f6a82; padding-bottom: 3px; }
    QLabel#moHinh { background: #e6f0fb; color: #134a7c; border: 1px solid #bcd3ea;
                    border-radius: 11px; padding: 3px 12px; }
    QLabel#chanTrang { color: #5f7488; font-size: %(nho)dpx; }
    QTabWidget::pane { background: white; border: 1px solid #c7d5e3; border-radius: 6px;
                       top: -1px; }
    QTabBar::tab { background: #e3ebf4; color: #254464; padding: 8px 18px; margin-right: 2px;
                   border-top-left-radius: 6px; border-top-right-radius: 6px;
                   border-bottom: 3px solid transparent; }
    QTabBar::tab:selected { background: white; color: #0755a3; font-weight: bold;
                            border-bottom-color: #0966be; }
    QLabel#tieuDe { font-size: %(vua)dpx; font-weight: bold; color: #143f69; }
    QLabel#goiY { color: #4f6a82; }
    QComboBox, QLineEdit, QPlainTextEdit, QTextBrowser, QTableView, QComboBox QAbstractItemView {
        background: white; border: 1px solid #a9bdd0; border-radius: 5px;
        alternate-background-color: #f4f8fc; gridline-color: #e1e9f1; }
    QComboBox, QLineEdit, QPlainTextEdit { padding: 5px 8px; }
    QComboBox QAbstractItemView::item { padding: 6px; }
    QComboBox:focus, QLineEdit:focus, QPlainTextEdit:focus, QTableView:focus {
        border: 1px solid #0866bd; }
    QTableView { selection-background-color: #cfe2f7; selection-color: #0f2b45; }
    QPushButton { background: #f5f9ff; color: #124876; border: 1px solid #a9bdd0;
                  padding: 6px 14px; border-radius: 5px; }
    QPushButton:hover, QTabBar::tab:!selected:hover { background: #dbeaff; }
    QPushButton:focus { border-color: #0755a3; }
    QPushButton#chinh { background: #075bad; color: white; font-weight: bold;
                        padding: 8px 22px; border: 1px solid #075bad; }
    QPushButton#chinh:hover { background: #004583; }
    QPushButton:disabled, QPushButton#chinh:disabled { color: #7a8c9c; background: #e9eff5;
                                                      border-color: #d3dde7; }
    QHeaderView::section { background: #e8f0f9; color: #163f64; font-weight: bold;
                          border: none; border-right: 1px solid #d0deec;
                          border-bottom: 2px solid #b9cfe5; padding: 4px 3px; }
    QGroupBox { background: #f6f9fd; border: 1px solid #d3e0ed; border-radius: 6px;
                margin-top: %(co)dpx; padding-top: 4px; font-weight: bold; }
    QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; color: #214c74; }
    QCheckBox, QRadioButton { spacing: 6px; }
    QTextBrowser#canhBao { background: #fff5e0; color: #6e3800; border: 1px solid #e0b25c;
                           border-left: 4px solid #d18a14; padding: 2px 4px; }
    QSplitter::handle { background: #e8eef5; }
    QSplitter::handle:hover { background: #c9daec; }
    QToolTip { background: #fff; color: #162e46; border: 1px solid #829ab1; padding: 3px; }
    """ % {"co": co, "nho": co - 2, "vua": co + 3, "lon": co + 9}
