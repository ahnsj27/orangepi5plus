#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description='XCG11860 stereo calibration tool')
    sub = p.add_subparsers(dest='command', required=True)

    c = sub.add_parser('capture')
    c.add_argument('--device', type=int, default=0)
    c.add_argument('--width', type=int, default=3840)
    c.add_argument('--height', type=int, default=1080)
    c.add_argument('--fps', type=float, default=15.0)
    c.add_argument('--board-cols', type=int, default=9)
    c.add_argument('--board-rows', type=int, default=6)
    c.add_argument('--square-size-mm', type=float, default=25.0)
    c.add_argument('--output-dir', default='./xcg11860_calib_images')
    c.add_argument('--display-width', type=int, default=1600)
    c.add_argument('--auto', action='store_true')
    c.add_argument('--auto-delay', type=float, default=1.2)
    c.add_argument('--sharpness-min', type=float, default=80.0)

    k = sub.add_parser('calibrate')
    k.add_argument('--board-cols', type=int, default=9)
    k.add_argument('--board-rows', type=int, default=6)
    k.add_argument('--square-size-mm', type=float, default=25.0)
    k.add_argument('--input-dir', default='./xcg11860_calib_images')
    k.add_argument('--output', default='./stereo_calibration.yml')
    k.add_argument('--alpha', type=float, default=0.0)

    v = sub.add_parser('verify')
    v.add_argument('--device', type=int, default=0)
    v.add_argument('--width', type=int, default=3840)
    v.add_argument('--height', type=int, default=1080)
    v.add_argument('--fps', type=float, default=15.0)
    v.add_argument('--calibration', default='./stereo_calibration.yml')
    v.add_argument('--display-width', type=int, default=1600)
    v.add_argument('--show-depth', action='store_true')
    v.add_argument('--min-depth', type=float, default=0.25)
    v.add_argument('--max-depth', type=float, default=8.0)

    return p.parse_args()


def open_camera(device, width, height, fps):
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f'cannot open /dev/video{device}')
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    af = cap.get(cv2.CAP_PROP_FPS)
    print(f'[INFO] /dev/video{device}: {aw}x{ah} @ {af:.2f}')
    if aw % 2:
        raise RuntimeError('combined stereo width must be even')
    print(f'[INFO] each eye: {aw//2}x{ah}')
    return cap


def split_stereo(frame):
    half = frame.shape[1] // 2
    return frame[:, :half].copy(), frame[:, half:].copy()


def resize_for_display(frame, max_width):
    if max_width <= 0 or frame.shape[1] <= max_width:
        return frame
    scale = max_width / frame.shape[1]
    return cv2.resize(frame, (max_width, int(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)


def put_text(img, text, xy, color=(255,255,255), scale=0.7):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), 4, cv2.LINE_AA)
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def detect(gray, board_size):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, board_size, flags)
    if not found:
        return False, None
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
    return True, corners


def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def run_capture(args):
    out = Path(args.output_dir)
    left_dir = out / 'left'
    right_dir = out / 'right'
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)

    cap = open_camera(args.device, args.width, args.height, args.fps)
    board = (args.board_cols, args.board_rows)
    count = len(list(left_dir.glob('left_*.png')))
    auto = args.auto
    last_save = 0.0

    print('[KEY] S/SPACE: save, A: auto toggle, Q/ESC: quit')
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            left, right = split_stereo(frame)
            gl = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            gr = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
            fl, cl = detect(gl, board)
            fr, cr = detect(gr, board)
            sl, sr = sharpness(gl), sharpness(gr)

            lv, rv = left.copy(), right.copy()
            if fl:
                cv2.drawChessboardCorners(lv, board, cl, fl)
            if fr:
                cv2.drawChessboardCorners(rv, board, cr, fr)

            view = np.hstack((lv, rv))
            good = fl and fr and sl >= args.sharpness_min and sr >= args.sharpness_min
            put_text(view, f'pairs={count} auto={auto} both={fl and fr} sharp=({sl:.0f},{sr:.0f})', (15,35), (0,255,0) if good else (0,0,255))
            cv2.imshow('XCG11860 Calibration Capture', resize_for_display(view, args.display_width))

            key = cv2.waitKey(1) & 0xff
            if key in (27, ord('q'), ord('Q')):
                break
            if key in (ord('a'), ord('A')):
                auto = not auto
                print(f'[INFO] auto={auto}')

            now = time.monotonic()
            save = key in (ord('s'), ord('S'), ord(' ')) or (auto and good and now-last_save >= args.auto_delay)
            if save:
                if not good:
                    print('[WARN] both boards must be detected and sharp')
                    continue
                stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
                lp = left_dir / f'left_{stamp}.png'
                rp = right_dir / f'right_{stamp}.png'
                cv2.imwrite(str(lp), left)
                cv2.imwrite(str(rp), right)
                count += 1
                last_save = now
                print(f'[SAVE] pair {count}: {lp.name}, {rp.name}')
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


def pair_files(root):
    root = Path(root)
    lefts = sorted((root/'left').glob('left_*.png'))
    rights = {p.name.replace('right_',''): p for p in (root/'right').glob('right_*.png')}
    pairs = []
    for lp in lefts:
        rp = rights.get(lp.name.replace('left_',''))
        if rp:
            pairs.append((lp,rp))
    return pairs


def run_calibrate(args):
    pairs = pair_files(args.input_dir)
    if len(pairs) < 10:
        raise RuntimeError(f'not enough pairs: {len(pairs)}; capture at least 15, recommended 25-40')

    board = (args.board_cols, args.board_rows)
    obj = np.zeros((args.board_rows*args.board_cols,3), np.float32)
    obj[:,:2] = np.mgrid[0:args.board_cols,0:args.board_rows].T.reshape(-1,2)
    obj *= args.square_size_mm / 1000.0

    objpoints, imgL, imgR, names = [], [], [], []
    image_size = None

    for i,(lp,rp) in enumerate(pairs,1):
        l = cv2.imread(str(lp)); r = cv2.imread(str(rp))
        if l is None or r is None or l.shape != r.shape:
            print(f'[SKIP] {lp.name}')
            continue
        gl = cv2.cvtColor(l, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
        fl, cl = detect(gl, board)
        fr, cr = detect(gr, board)
        if not (fl and fr):
            print(f'[SKIP] board not found: {lp.name}')
            continue
        image_size = (gl.shape[1], gl.shape[0])
        objpoints.append(obj.copy())
        imgL.append(cl); imgR.append(cr)
        names.append(f'{lp.name}|{rp.name}')
        print(f'[OK] {i}: {lp.name}')

    if len(objpoints) < 10:
        raise RuntimeError(f'valid pairs too few: {len(objpoints)}')

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-7)
    mono_flags = cv2.CALIB_RATIONAL_MODEL | cv2.CALIB_FIX_K4 | cv2.CALIB_FIX_K5 | cv2.CALIB_FIX_K6
    rms1,K1,D1,_,_ = cv2.calibrateCamera(objpoints,imgL,image_size,None,None,flags=mono_flags,criteria=criteria)
    rms2,K2,D2,_,_ = cv2.calibrateCamera(objpoints,imgR,image_size,None,None,flags=mono_flags,criteria=criteria)
    srms,K1,D1,K2,D2,R,T,E,F = cv2.stereoCalibrate(objpoints,imgL,imgR,K1,D1,K2,D2,image_size,criteria=criteria,flags=cv2.CALIB_USE_INTRINSIC_GUESS)

    R1,R2,P1,P2,Q,roi1,roi2 = cv2.stereoRectify(K1,D1,K2,D2,image_size,R,T,flags=cv2.CALIB_ZERO_DISPARITY,alpha=args.alpha)
    map1x,map1y = cv2.initUndistortRectifyMap(K1,D1,R1,P1,image_size,cv2.CV_32FC1)
    map2x,map2y = cv2.initUndistortRectifyMap(K2,D2,R2,P2,image_size,cv2.CV_32FC1)

    fs = cv2.FileStorage(args.output, cv2.FILE_STORAGE_WRITE)
    fs.write('calibration_version','XCG11860_STEREO_V1')
    fs.write('image_width',image_size[0]); fs.write('image_height',image_size[1])
    fs.write('board_cols',args.board_cols); fs.write('board_rows',args.board_rows)
    fs.write('square_size_mm',args.square_size_mm); fs.write('pair_count',len(objpoints))
    fs.write('rms_left',float(rms1)); fs.write('rms_right',float(rms2)); fs.write('stereo_rms',float(srms))
    fs.write('baseline_m',float(np.linalg.norm(T))); fs.write('focal_px',float(P1[0,0]))
    for name,val in [('K1',K1),('D1',D1),('K2',K2),('D2',D2),('R',R),('T',T),('E',E),('F',F),('R1',R1),('R2',R2),('P1',P1),('P2',P2),('Q',Q),('map1x',map1x),('map1y',map1y),('map2x',map2x),('map2y',map2y)]:
        fs.write(name,val)
    fs.release()

    print('========== RESULT ==========')
    print(f'output      : {Path(args.output).resolve()}')
    print(f'valid pairs : {len(objpoints)}')
    print(f'left RMS    : {rms1:.6f}')
    print(f'right RMS   : {rms2:.6f}')
    print(f'stereo RMS  : {srms:.6f}')
    print(f'baseline    : {np.linalg.norm(T)*1000:.3f} mm')
    print(f'focal       : {P1[0,0]:.3f} px')
    return 0


def load_calib(path):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise RuntimeError(f'cannot open {path}')
    data = {}
    for n in ['image_width','image_height']:
        data[n] = int(fs.getNode(n).real())
    for n in ['Q','map1x','map1y','map2x','map2y']:
        data[n] = fs.getNode(n).mat()
    fs.release()
    return data


def colorize_depth(depth,min_d,max_d):
    valid = np.isfinite(depth) & (depth > min_d) & (depth < max_d)
    mono = np.zeros(depth.shape,np.uint8)
    mono[valid] = (255*(1-(depth[valid]-min_d)/(max_d-min_d))).astype(np.uint8)
    color = cv2.applyColorMap(mono,cv2.COLORMAP_TURBO)
    color[~valid] = 0
    return color


def run_verify(args):
    calib = load_calib(args.calibration)
    cap = open_camera(args.device,args.width,args.height,args.fps)
    matcher = cv2.StereoSGBM_create(minDisparity=0,numDisparities=192,blockSize=5,P1=8*25,P2=32*25,disp12MaxDiff=1,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    print('[KEY] Q/ESC: quit, S: save rectified pair')
    try:
        while True:
            ok,frame = cap.read()
            if not ok:
                continue
            left,right = split_stereo(frame)
            expected = (calib['image_width'],calib['image_height'])
            if (left.shape[1],left.shape[0]) != expected:
                raise RuntimeError(f'current eye size {(left.shape[1],left.shape[0])} != calibration size {expected}')
            lr = cv2.remap(left,calib['map1x'],calib['map1y'],cv2.INTER_LINEAR)
            rr = cv2.remap(right,calib['map2x'],calib['map2y'],cv2.INTER_LINEAR)
            view = np.hstack((lr,rr))
            for y in range(50,view.shape[0],50):
                cv2.line(view,(0,y),(view.shape[1],y),((37*y)%255,(83*y)%255,(151*y)%255),1)
            put_text(view,'Matching points should be on the same horizontal line',(15,35))
            cv2.imshow('XCG11860 Rectification Verify',resize_for_display(view,args.display_width))

            if args.show_depth:
                gl = cv2.cvtColor(lr,cv2.COLOR_BGR2GRAY)
                gr = cv2.cvtColor(rr,cv2.COLOR_BGR2GRAY)
                disp = matcher.compute(gl,gr).astype(np.float32)/16.0
                valid = disp > 0.5
                pts = cv2.reprojectImageTo3D(np.where(valid,disp,0).astype(np.float32),calib['Q'])
                depth = np.abs(pts[:,:,2]); depth[~valid] = np.nan
                cv2.imshow('XCG11860 Depth',resize_for_display(colorize_depth(depth,args.min_depth,args.max_depth),args.display_width//2))

            key = cv2.waitKey(1)&0xff
            if key in (27,ord('q'),ord('Q')):
                break
            if key in (ord('s'),ord('S')):
                stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                cv2.imwrite(f'rectified_left_{stamp}.png',lr)
                cv2.imwrite(f'rectified_right_{stamp}.png',rr)
                print(f'[SAVE] rectified pair {stamp}')
    finally:
        cap.release(); cv2.destroyAllWindows()
    return 0


def main():
    args = parse_args()
    try:
        if args.command == 'capture': return run_capture(args)
        if args.command == 'calibrate': return run_calibrate(args)
        if args.command == 'verify': return run_verify(args)
    except KeyboardInterrupt:
        print('\n[INFO] interrupted')
        return 0
    except Exception as e:
        print(f'[ERROR] {e}',file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
