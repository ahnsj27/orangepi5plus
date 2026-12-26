#!/usr/bin/env python3
"""Patch only the RGB/IR window layout, preserving the installed camera logic."""
import ast
from datetime import datetime
import os
from pathlib import Path
import sys
import tempfile

MARKER = '# RGB_IR_COMPACT_LAYOUT_V1'
CHANGES = [
    ('    QPushButton,\n', '    QPushButton,\n    QScrollArea,\n    QSizePolicy,\n'),
    ('        self.video_label = QLabel()\n',
     '        self.video_label = QLabel()\n'
     '        ' + MARKER + '\n'
     '        self.video_label.setMinimumSize(1, 1)\n'
     '        self.video_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)\n'),
    ('        self.db_list = QListWidget()\n',
     '        self.db_list = QListWidget()\n'
     '        self.db_list.setMinimumHeight(60)\n'
     '        self.db_list.setMaximumHeight(110)\n'),
    ('        right_panel = QVBoxLayout()\n',
     '        right_panel = QVBoxLayout()\n'
     '        right_panel.setContentsMargins(6, 6, 6, 6)\n'
     '        right_panel.setSpacing(3)\n'),
    ('        main_layout = QHBoxLayout()\n'
     '        main_layout.addWidget(self.video_label, stretch=4)\n'
     '        main_layout.addLayout(right_panel, stretch=1)\n',
     '        settings_widget = QWidget()\n'
     '        settings_widget.setLayout(right_panel)\n'
     '        settings_font = settings_widget.font()\n'
     '        settings_font.setPointSize(9)\n'
     '        settings_widget.setFont(settings_font)\n'
     '        for control in (self.camera_button, self.led_button, self.name_input,\n'
     '                        self.register_button, self.threshold_spin, self.delete_button):\n'
     '            control.setMinimumHeight(24)\n'
     '        self.settings_scroll = QScrollArea()\n'
     '        self.settings_scroll.setWidgetResizable(True)\n'
     '        self.settings_scroll.setFixedWidth(240)\n'
     '        self.settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)\n'
     '        self.settings_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)\n'
     '        self.settings_scroll.setWidget(settings_widget)\n'
     '        main_layout = QHBoxLayout()\n'
     '        main_layout.setContentsMargins(6, 6, 6, 6)\n'
     '        main_layout.setSpacing(6)\n'
     '        main_layout.addWidget(self.video_label, stretch=1)\n'
     '        main_layout.addWidget(self.settings_scroll)\n'),
]


def patched(source):
    if MARKER in source:
        return source
    result = source
    for before, after in CHANGES:
        if result.count(before) != 1:
            raise ValueError('지원하는 GUI 코드와 구성이 다릅니다. 원본 파일은 변경하지 않았습니다.\n'
                             '현재 face_gui_rknn_demo.py를 첨부해 주세요.\n'
                             f'확인 실패 위치: {before.splitlines()[0]}')
        result = result.replace(before, after, 1)
    result = result.replace('        right_panel.addSpacing(15)', '        right_panel.addSpacing(5)')
    ast.parse(result)
    return result


def main():
    target = Path(sys.argv[1]).expanduser() if len(sys.argv)>1 else (
        Path.home() / 'nfs/rgb_ir/face_recognition/face_gui_rknn_demo.py')
    original = target.read_text()
    updated = patched(original)
    if updated == original:
        print('이미 화면 크기 수정이 적용되어 있습니다.')
        return
    backup = target.with_name(target.name + '.bak_layout_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    backup.write_bytes(target.read_bytes())
    os.chmod(backup, target.stat().st_mode & 0o777)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=target.parent,
                                         prefix='.layout_', delete=False) as f:
            temp = Path(f.name)
            f.write(updated)
        os.chmod(temp, target.stat().st_mode & 0o777)
        temp.replace(target)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()
    print(f'수정 완료: {target}')
    print(f'원본 백업: {backup}')
    print('대시보드의 전체종료 버튼으로 종료한 뒤 다시 실행하세요.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, SyntaxError) as exc:
        print(f'[ERROR] {exc}', file=sys.stderr)
        raise SystemExit(1)
