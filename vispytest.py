# -*- coding: utf-8 -*-
"""
Created on Fri Jun 19 17:07:06 2026

@author: WoojaeButterworth
"""

from vispy import app, scene

app.use('PySide2')
# 캔버스 생성 및 뷰 설정
canvas = scene.SceneCanvas(keys='interactive', size=(600, 400), show=True)
view = canvas.central_widget.add_view()

# 3D 축 추가
axis = scene.visuals.XYZAxis(parent=view.scene)

# 카메라 설정
view.camera = 'turntable'  # 또는 'arcball'

# 애플리케이션 실행
if __name__ == '__main__':
    app.run()