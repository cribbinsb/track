"""Draw detections and poses on a Display."""


def kp_line(display, kp, pts, thickness=2, clr="half_blue"):
    a=pts[0]
    b=pts[1]
    c=None
    if len(pts)>2:
        c=pts[2]
    x0=kp[3*a+0]
    y0=kp[3*a+1]
    v0=kp[3*a+2]
    x1=kp[3*b+0]
    y1=kp[3*b+1]
    v1=kp[3*b+2]
    if v0==0:
        return
    if v1==0:
        return
    if c is not None:
        x2=kp[3*c+0]
        y2=kp[3*c+1]
        v2=kp[3*c+2]
        if v2==0:
            return
        x1=0.5*(x1+x2)
        y1=0.5*(y1+y2)
    display.draw_line([x0,y0], [x1,y1], clr, thickness=thickness)


def draw_pose(display, kp=None, pose_pos=None, pose_conf=None, thickness=2, clr="half_blue"):
    if kp is None:
        assert pose_pos is not None, "one of kp and pose_pos,conf needs to be set"
        n=len(pose_conf)
        kp=[0]*3*n
        for i in range(n):
            kp[3*i+0]=pose_pos[i][0]
            kp[3*i+1]=pose_pos[i][1]
            kp[3*i+2]=pose_conf[i+0]

    lines=[[0,1],[0,2],[0, 5, 6],[1, 3],[2, 4],[5, 6],
            [5, 11],[6,12],[11,12],[5,7],[7,9],[6,8],
            [8,10],[11,13],[13,15],[12,14],[14,16]]
    for l in lines:
        kp_line(display, kp, l, thickness=thickness, clr=clr)


def draw_boxes(display,
               an,
               class_names=None,
               highlight_index=None,
               alt_clr=False,
               attributes=None,
               extra_text=None
               ):

    for index,a in enumerate(an):
        highlight=index==highlight_index
        if alt_clr:
            clr="half_cyan"
        else:
            clr="half_green"
        thickness=2
        if highlight:
            clr="flashing_yellow"
            thickness=4
        display.draw_box(a["box"], clr=clr, thickness=thickness)
        if "subbox" in a:
            display.draw_box(a["subbox"], clr="half_cyan", thickness=thickness)
            display.draw_text("fsb", a["subbox"][0], a["subbox"][3])

        if class_names==None or not a["class"]<len(class_names):
            label=f"Class_{a['class']}"
        else:
            label=class_names[a["class"]]
        label+=" "
        label+="{:4.2f} ".format(a["confidence"])

        if "face_points" in a:
            fp=a["face_points"]
            for i in range(5):
                if fp[3*i+2]!=0:
                    clr="half_red"
                    if i==0 or i==3: # RIGHT points
                        clr="half_yellow"
                    display.draw_circle([fp[3*i+0], fp[3*i+1]], radius=0.002, clr=clr)

        if "pose_points" in a:
            kp=a["pose_points"]
            draw_pose(display, kp=kp, thickness=thickness)

        display.draw_text(label, a["box"][0], a["box"][3])

    if highlight_index is not None and extra_text is None:
        extra_text=""
        a=an[highlight_index]
        extra_text+=f"Class: {class_names[a['class']]}\n"
        if "track_id" in a and a["track_id"]!=0:
            extra_text+=f"ID : {a['track_id']:x}\n"
        extra_text+=f"Box: L:{a['box'][0]:0.3f} T:{a['box'][1]:0.3f} R:{a['box'][2]:0.3f} B:{a['box'][3]:0.3f}\n"
        if 'subbox' in a:
            extra_text+=f"SubBox: L:{a['subbox'][0]:0.3f} T:{a['subbox'][1]:0.3f} R:{a['subbox'][2]:0.3f} B:{a['subbox'][3]:0.3f}\n"
        extra_text+=f"W:{(a['box'][2]-a['box'][0]):0.3f} H:{(a['box'][3]-a['box'][1]):0.3f}"
        if 'subbox' in a:
            extra_text+=f"SW:{(a['subbox'][2]-a['subbox'][0]):0.3f} SH:{(a['subbox'][3]-a['subbox'][1]):0.3f} C:{a['subbox_conf']:0.2f} "
        if "fiqa_score" in a:
            extra_text+=f" FIQA {a['fiqa_score']:0.3f}"
        extra_text+="\n"
        attribute_text=""
        if attributes is not None:
            if "attrs" in a:
                l=list(range(len(a["attrs"])))
                l=[x for _, x in sorted(zip(a["attrs"], l), reverse=True)]
                for i in l:
                    attr=a["attrs"][i]
                    if attr>0.2:
                        attribute_text+=f"{attributes[i]}={attr:0.2f}\n"
        extra_text+=attribute_text
        if "feats" in a and a["feats"] is not None:
            f=a["feats"]
            extra_text+=f"\nFeat len {len(f)} :"
            for i in f[-8:-5]:
                extra_text+=f" {int(i):d}"

    if extra_text is not None:
        display.draw_text(extra_text, 0.05, 0.05, unmap=False, fontScale=0.5)


def make_class_remap_table(s_cl, d_cl, missing_val=None):
    remap=[missing_val]*len(s_cl)
    for i,cl in enumerate(d_cl):
        if cl in s_cl:
            remap[s_cl.index(cl)]=i
    return remap
