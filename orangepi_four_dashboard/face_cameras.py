"""Read V4L2 identities without streaming; keep face devices separate from stereo."""
import fcntl
import json
import os
from pathlib import Path
import re
import struct


def inventory():
    devices=[]
    for node in Path('/sys/class/video4linux').glob('video*'):
        if not re.fullmatch(r'video\d+', node.name):
            continue
        index=int(node.name[5:])
        info={'index':index,'name':'','capture':False,'usb_id':'','error':''}
        try:
            info['name']=(node/'name').read_text().strip()
            device=(node/'device').resolve()
            for parent in (device,*device.parents):
                if (parent/'idVendor').is_file() and (parent/'idProduct').is_file():
                    info['usb_id']=(parent/'idVendor').read_text().strip().lower()+':'+(parent/'idProduct').read_text().strip().lower()
                    break
            fd=os.open(f'/dev/video{index}',os.O_RDONLY|os.O_NONBLOCK)
            try:
                data=bytearray(104)
                fcntl.ioctl(fd,0x80685600,data,True)  # VIDIOC_QUERYCAP
                _,card,_,_,capabilities,device_caps,*_=struct.unpack('16s32s32sIII3I',data)
                info['name']=card.split(b'\0',1)[0].decode(errors='replace') or info['name']
                caps=device_caps if capabilities & 0x80000000 else capabilities
                info['capture']=bool(caps & (0x1|0x1000))
            finally:
                os.close(fd)
        except OSError as exc:
            info['error']=str(exc)
        devices.append(info)
    return sorted(devices,key=lambda item:item['index'])


def is_stereo(device):
    return device.get('usb_id','').lower()=='1bcf:0b15' or bool(re.search(r'xcg11860|stereo',device['name'],re.I))


def role_name(device):
    name=device['name']
    rgb=bool(re.search(r'(?<![a-z])rgb(?![a-z])',name,re.I))
    ir=bool(re.search(r'(?<![a-z])ir(?![a-z])|infrared',name,re.I))
    return 'RGB' if rgb and not ir else ('IR' if ir and not rgb else None)


def resolve_cameras(args,devices):
    usable={d['index']:d for d in devices if d['capture']}
    named={role:[d['index'] for d in usable.values() if not is_stereo(d) and role_name(d)==role]
           for role in ('RGB','IR')}
    selected={}
    for role,configured in (('RGB',args.rgb_camera),('IR',args.ir_camera)):
        matches=named[role]
        if len(matches)==1:
            selected[role]=matches[0]
        elif len(matches)>1:
            if configured in matches:
                selected[role]=configured
            else:
                raise ValueError(f'{role} 카메라 후보가 여러 개입니다: {matches}. --rgb-camera/--ir-camera를 지정하세요.')
        else:
            device=usable.get(configured)
            if device and is_stereo(device):
                raise ValueError(f'/dev/video{configured}는 스테레오 장치입니다. 얼굴 {role} 장치로 사용할 수 없습니다. python3 face_cameras.py 결과를 확인하세요.')
            if not device or role_name(device) not in (None,role):
                raise ValueError(f'{role} 캡처 장치를 찾지 못했습니다. python3 face_cameras.py 결과를 확인하세요.')
            selected[role]=configured
    rgb,ir=selected['RGB'],selected['IR']
    if rgb==ir:
        raise ValueError('RGB/IR에 서로 다른 캡처 장치를 지정하세요.')
    # Interpret the original launcher's requested start mode before renumbering.
    if args.camera==args.rgb_camera:
        camera=rgb
    elif args.camera==args.ir_camera:
        camera=ir
    elif args.camera in (rgb,ir):
        camera=args.camera
    else:
        raise ValueError('--camera는 선택된 RGB/IR 중 하나여야 합니다.')
    return camera,rgb,ir


if __name__=='__main__':
    print(json.dumps(inventory(),ensure_ascii=False,indent=2))
