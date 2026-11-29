import csv
import io
import math
import tempfile
from collections import deque
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import streamlit as st
import supervision as sv
from ultralytics import YOLO
from sports.configs.soccer import SoccerPitchConfiguration

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "examples/soccer/data"
DETAIL = {"Skeleton": "yolo11n-pose.pt", "Silhouette": "yolo11n-seg.pt"}
LINKS = ((5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16))
WHITE, GOLD, MINT, GREY = (243,248,246), (113,207,255), (178,229,91), (178,194,192)
DARK = (21,26,24)
OFFICIAL_BLUE = (246, 200, 119)
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Replay:
    def __init__(self, density, mode):
        self.k = density
        self.mode = mode
        self.canvas = np.empty((1080*density, 1920*density, 3), np.uint8)
        self.badges = []
        self.history = deque()
        self.pitch_paths = {}

    def point(self, x, y):
        return round(x*self.k), round(y*self.k)

    def line(self, a, b, color, thickness):
        cv2.line(self.canvas, self.point(*a), self.point(*b), color, thickness*self.k, cv2.LINE_AA)

    def text(self, value, xy, color=WHITE, size=.72, weight=2):
        cv2.putText(self.canvas, value, self.point(*xy), FONT, size*self.k, color, weight*self.k, cv2.LINE_AA)

    def badge(self, value, x, y, color):
        width = 20 + cv2.getTextSize(value, FONT, .76, 2)[0][0]
        x = min(944-width, max(32, x))
        for offset in (0, -35, 35, -70):
            top = min(590, max(108, y+offset))
            rect = x, top, x+width, top+31
            if any(x < d and x+width > a and top < e and top+31 > b for a,b,d,e in self.badges):
                continue
            self.badges.append(rect)
            cv2.rectangle(self.canvas, self.point(x, top), self.point(x+width, top+31), DARK, -1)
            self.line((x,top), (x,top+31), color, 3)
            self.text(value, (x+9,top+23), color, .76)
            return

    def fit(self, frame, x, y, width, height):
        if not frame.size:
            return None
        fh, fw = frame.shape[:2]
        ratio = min(width/fw, height/fh)
        sw, sh = max(1, min(width,round(fw*ratio))), max(1,min(height,round(fh*ratio)))
        left, top = x+(width-sw)//2, y+(height-sh)//2
        px, py = self.point(left, top)
        self.canvas[py:py+sh*self.k, px:px+sw*self.k] = cv2.resize(
            frame, (sw*self.k,sh*self.k), interpolation=cv2.INTER_AREA if ratio*self.k < 1 else cv2.INTER_CUBIC
        )
        return lambda p: (left+p[0]*sw/fw, top+p[1]*sh/fh)

    def draw_camera_positions(self, frame, tracks, focus):
        left, top, width, height = 1000, 122, 864, 475
        cv2.rectangle(self.canvas, self.point(left,top),
                      self.point(left+width,top+height), (51,67,45), -1)
        for step in range(1, 8):
            x = left + width*step/8
            y = top + height*step/8
            self.line((x,top),(x,top+height),(64,79,57),1)
            self.line((left,y),(left+width,y),(64,79,57),1)
        h, w = frame.shape[:2]
        for key, (a,b,c,d) in tracks.items():
            center = self.point(left+(a+c)/2*width/w, top+d*height/h)
            color = GOLD if key == focus else MINT
            cv2.circle(self.canvas, center, 10*self.k, DARK, -1, cv2.LINE_AA)
            cv2.circle(self.canvas, center, 7*self.k, color, -1, cv2.LINE_AA)
        self.text("CAMERA POSITIONS  /  PITCH ALIGNMENT UNAVAILABLE", (1000,649), GREY, .56)

    def draw_tactical_map(self, tactical, focus, links, second):
        x, y, width, height = 1066, 122, 732, 474
        stripe = ((52, 72, 55), (48, 66, 50))
        for i in range(12):
            cv2.rectangle(self.canvas, self.point(x+i*61,y), self.point(x+(i+1)*61,y+height),
                          stripe[i % 2], -1)
        field = (137, 164, 143)

        def at(point):
            return x + point[0]*width/105, y + point[1]*height/68

        cv2.rectangle(self.canvas, self.point(x,y), self.point(x+width,y+height),
                      field, 2*self.k, cv2.LINE_AA)
        self.line(at((52.5,0)), at((52.5,68)), field, 2)
        cv2.ellipse(self.canvas, self.point(*at((52.5,34))),
                    self.point(9.15*width/105,9.15*height/68), 0, 0, 360,
                    field, 2*self.k, cv2.LINE_AA)
        for side, direction in ((0,1),(105,-1)):
            for depth, half in ((16.5,20.16),(5.5,9.16)):
                a, b = sorted((side, side+direction*depth))
                cv2.rectangle(self.canvas, self.point(*at((a,34-half))), self.point(*at((b,34+half))),
                              field, 2*self.k, cv2.LINE_AA)
        if tactical is None:
            self.text("PITCH ALIGNMENT UNAVAILABLE", (1020,649), GREY, .65)
            return
        players, ball = tactical
        paths = {}
        for key, point in players.items():
            trail = self.pitch_paths.get(key, deque(maxlen=120))
            if trail and (second - trail[-1][0] > .25 or
                          np.linalg.norm(point-trail[-1][1]) > 2.5):
                trail.clear()
            trail.append((second, point))
            while trail and second-trail[0][0] > 1.5:
                trail.popleft()
            if len(trail) > 1:
                path = np.asarray([self.point(*at(position)) for _,position in trail], np.int32)
                color = GOLD if key == focus else (96,153,112)
                cv2.polylines(self.canvas, [path], False, color, 2*self.k, cv2.LINE_AA)
            paths[key] = trail
        self.pitch_paths = paths
        for neighbor, meters in links:
            if focus in players and neighbor in players and meters is not None:
                self.line(at(players[focus]),at(players[neighbor]),GOLD,2)
        for key, point in players.items():
            px, py = at(point)
            accent = GOLD if key == focus else MINT
            center = self.point(px,py)
            cv2.circle(self.canvas, center, 10*self.k, DARK, -1, cv2.LINE_AA)
            cv2.circle(self.canvas, center, 7*self.k, accent, -1, cv2.LINE_AA)
        for point in self.mapped_officials:
            px, py = at(point)
            center = self.point(px, py)
            cv2.circle(self.canvas, center, 11*self.k, DARK, -1, cv2.LINE_AA)
            cv2.circle(self.canvas, center, 9*self.k, OFFICIAL_BLUE, -1, cv2.LINE_AA)
            self.text("R", (px-5, py+5), DARK, .42, 1)
        if ball is not None:
            center = self.point(*at(ball))
            cv2.circle(self.canvas, center, 8*self.k, DARK, -1, cv2.LINE_AA)
            cv2.circle(self.canvas, center, 5*self.k, WHITE, -1, cv2.LINE_AA)
        self.text(f"MAPPED / {len(players)} PLAYERS, {len(self.mapped_officials)} OFFICIALS",
                  (1020,649), MINT, .65)

    def draw_body_overlay(self, detail, tracks, project, paint=True):
        rendered = 0
        for kind, result in detail:
            if kind == "Silhouette" and result.masks is not None:
                if not paint:
                    if any(len(polygon) >= 3 and np.isfinite(polygon).all()
                           for polygon in result.masks.xy):
                        return True
                    continue
                polygons = [
                    np.asarray([self.point(*project(point)) for point in polygon], dtype=np.int32)
                    for polygon in result.masks.xy
                    if len(polygon) >= 3 and np.isfinite(polygon).all()
                ]
                for polygon in polygons:
                    x, y, w, h = cv2.boundingRect(polygon)
                    region = self.canvas[y:y+h, x:x+w]
                    if not region.size:
                        continue
                    tint = region.copy()
                    cv2.fillPoly(tint, [polygon - (np.array([x, y], dtype=np.int32))], MINT)
                    cv2.addWeighted(tint, .32, region, .68, 0, dst=region)
                    cv2.polylines(self.canvas, [polygon], True, MINT, 2*self.k, cv2.LINE_AA)
                    rendered += 1
            elif kind == "Skeleton" and result.keypoints is not None and result.keypoints.conf is not None:
                for joints, confidence in zip(result.keypoints.xy.cpu().numpy(),
                                              result.keypoints.conf.cpu().numpy()):
                    for a, b in LINKS:
                        segment = joints[[a, b]]
                        if min(confidence[a], confidence[b]) < .5:
                            continue
                        if not np.isfinite(segment).all() or (segment <= 0).any():
                            continue
                        if not paint:
                            return True
                        start, end = (project(point) for point in segment)
                        self.line(start, end, DARK, 5)
                        self.line(start, end, GOLD, 2)
                        for joint in (start, end):
                            cv2.circle(self.canvas, self.point(*joint), 2*self.k, WHITE, -1, cv2.LINE_AA)
                        rendered += 1

        if self.mode == "Boxes":
            for box in tracks.values():
                cv2.rectangle(self.canvas, self.point(*project(box[:2])),
                              self.point(*project(box[2:])), MINT, 2*self.k, cv2.LINE_AA)
        return bool(rendered) or self.mode == "Boxes"

    def draw(self, frame, detail, tracks, focus, links, state, second, ball, carrier_status, tactical=None):
        self.canvas[:] = (25,31,29)
        self.badges.clear()
        self.text("MATCH REVIEW", (32,56), size=1.3)
        self.text(f"{second:05.1f}s", (1740,56), MINT, 1)
        self.text(f"MATCH FOOTAGE / {len(tracks)} PLAYERS, {len(self.official_boxes)} OFFICIALS",
                  (32,95), MINT, .65)
        tactical_mode = self.mode == "Tactical Pitch" or not self.draw_body_overlay(
            detail, tracks, project=None, paint=False
        )
        heading = "TACTICAL PITCH" if tactical is not None else "CAMERA POSITIONS"
        if tactical_mode and self.mode != "Tactical Pitch":
            heading += f"  /  {self.mode.upper()} FALLBACK"
        if not tactical_mode:
            heading = f"{self.mode.upper()} OVERLAY"
        self.text(heading, (976,95), MINT, .65)
        map_to_video = self.fit(frame,32,108,912,513)
        draw_coverage(self, map_to_video)
        if tactical_mode and tactical is not None:
            self.draw_tactical_map(tactical, focus, links, second)
        elif tactical_mode:
            self.draw_camera_positions(frame, tracks, focus)
        else:
            map_to_body = self.fit(frame,976,108,912,513)
            self.draw_body_overlay(detail, tracks, map_to_body)
        self.text("BALL CARRIER", (976,682), MINT, .68)
        if focus is not None:
            x1,y1,x2,y2 = tracks[focus].astype(int)
            pad = max(6, (y2-y1)//4)
            crop = frame[max(0,y1-pad):y2+pad+1,max(0,x1-pad):x2+pad+1]
            self.fit(crop,976,704,400,300)
            self.text(f"TRACK #{focus}  /  ESTIMATED", (1410,748), GOLD, .64)
        else:
            self.text(carrier_status, (976,735), GREY, .56)
        if ball is not None:
            center = self.point(*map_to_video(ball))
            cv2.circle(self.canvas, center, 10*self.k, DARK, 5*self.k, cv2.LINE_AA)
            cv2.circle(self.canvas, center, 10*self.k, WHITE, 2*self.k, cv2.LINE_AA)
        if state:
            self.text(state, (32,682), GOLD if links and links[0][1] is not None else GREY)
        self.history.append((second, len(tracks)))
        while self.history[0][0] < second - 8:
            self.history.popleft()
        start = max(0, second - 8)
        ceiling = max(24, max(count for _, count in self.history))
        self.line((32,1000),(944,1000),GREY,1)
        points = np.asarray([
            self.point(32+(time-start)*114,1000-count*66/ceiling)
            for time,count in self.history
        ],dtype=np.int32)
        if len(points) > 1:
            cv2.polylines(self.canvas,[points],False,MINT,2*self.k,cv2.LINE_AA)
        self.text("VISIBLE TRACKS  /  LAST 8 SECONDS", (32,1035), GREY, .58, 1)

        feet = {key: map_to_video(((box[0]+box[2])/2,box[3])) for key,box in tracks.items()}
        for other, meters in links:
            a,b = feet[focus], feet[other]
            color = GOLD if meters is not None else GREY
            self.line(a,b,DARK,7)
            self.line(a,b,color,3)
            for point in (a,b):
                cv2.ellipse(self.canvas,self.point(*point),(13*self.k,5*self.k),0,0,360,DARK,5*self.k,cv2.LINE_AA)
                cv2.ellipse(self.canvas,self.point(*point),(13*self.k,5*self.k),0,0,360,color,2*self.k,cv2.LINE_AA)
            if meters is not None:
                self.badge(f"~{meters:.1f} m",(a[0]+b[0])/2,(a[1]+b[1])/2-31,color)

        for key in sorted(tracks, key=lambda key: (key != focus, -np.ptp(tracks[key][[1,3]]))):
            x1,y1 = map_to_video(tracks[key][:2])
            x2,y2 = map_to_video(tracks[key][2:])
            color = GOLD if key == focus else MINT
            for x,dx in ((x1,1),(x2,-1)):
                for y,dy in ((y1,1),(y2,-1)):
                    points = np.array([self.point(x,y+dy*min(18,(y2-y1)/3)), self.point(x,y),
                                       self.point(x+dx*min(14,(x2-x1)/3),y)],np.int32)
                    for shade,thickness in ((DARK,5),(color,2)):
                        cv2.polylines(self.canvas,[points],False,shade,thickness*self.k,cv2.LINE_AA)
            if not tactical_mode or key == focus:
                self.badge(f"#{key}",x1,y1-35,color)
        return self.canvas


class BallCarrier:
    def __init__(self, device, fps):
        self.model = YOLO(str(DATA / "football-ball-detection.pt"))
        self.device = device
        self.confirm_frames = max(2, math.ceil(fps * .12))
        self.reset()

    def reset(self):
        self.candidate = None
        self.carrier = None
        self.streak = 0

    def update(self, frame, tracks):
        prediction = self.model.predict(
            frame, imgsz=1280, conf=.25, device=self.device, verbose=False
        )[0]
        boxes = prediction.boxes
        if boxes is None or not len(boxes):
            self.reset()
            return None, None, "BALL NOT VISIBLE"

        coordinates = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        order = np.argsort(-scores)
        best = order[0]
        ball = (coordinates[best, :2] + coordinates[best, 2:]) / 2
        if not np.isfinite(ball).all():
            self.reset()
            return None, None, "BALL LOCATION UNAVAILABLE"
        if len(order) > 1 and scores[best] - scores[order[1]] < .08:
            second = coordinates[order[1]].reshape(2, 2).mean(axis=0)
            if np.linalg.norm(ball - second) > 8:
                self.reset()
                return None, None, "BALL DETECTION AMBIGUOUS"

        candidates = []
        for track, (left, top, right, bottom) in tracks.items():
            height = bottom - top
            if height < 8:
                continue
            dx = (ball[0] - (left + right) / 2) / height
            dy = (ball[1] - bottom) / height
            # Reject balls clearly above the feet or far outside playing reach.
            if -.35 <= dy <= .30:
                distance = float(np.hypot(dx, 1.5 * dy))
                if distance < .48:
                    candidates.append((distance, track))

        candidates.sort()
        if not candidates or (
            len(candidates) > 1 and candidates[1][0] - candidates[0][0] < .10
        ):
            self.reset()
            return None, ball, "CARRIER UNCLEAR"

        track = candidates[0][1]
        if track == self.candidate:
            self.streak += 1
        else:
            self.candidate = track
            self.streak = 1

        if self.streak >= self.confirm_frames:
            self.carrier = track
        if self.carrier != track:
            return None, ball, "CHECKING BALL CONTROL"
        return track, ball, f"ESTIMATED BALL CARRIER  #{track}"


def project_tactical(frame, tracks, ball, model, vertices, device,
                     *, official_boxes=(), mapped_officials=None):
    height, width = frame.shape[:2]
    result = model.predict(frame, device=device, verbose=False)[0]
    points = sv.KeyPoints.from_ultralytics(result)
    if not len(points.xy):
        return None
    image = points.xy[0].copy()
    valid = (image > 1).all(axis=1) & np.isfinite(image).all(axis=1)
    if points.confidence is not None:
        valid &= points.confidence[0] >= .45
    if image.shape != vertices.shape or valid.sum() < 5:
        return None
    transform, mask = cv2.findHomography(vertices[valid], image[valid], cv2.RANSAC,
                                         .005*np.hypot(width, height))
    if transform is None or mask is None or mask.sum() < 5 or mask.mean() < .65:
        return None
    inliers = image[valid][mask.ravel().astype(bool)]
    if cv2.contourArea(cv2.convexHull(inliers)) < .009*width*height:
        return None
    invertible, inverse = cv2.invert(transform)
    if not invertible or not np.isfinite(inverse).all():
        return None
    ids = list(tracks)
    feet = [((a+c)/2, d) for a,b,c,d in tracks.values()]
    feet.extend(((a+c)/2, d) for a,b,c,d in official_boxes)
    if ball is not None:
        feet.append(ball)
    if not feet:
        return {}, None
    projected = cv2.perspectiveTransform(np.asarray(feet, np.float32)[:, None], inverse).reshape(-1, 2)
    valid = np.isfinite(projected).all(axis=1) & (projected >= 0).all(axis=1)
    valid &= (projected <= [105, 68]).all(axis=1)
    players = {key: point for key, point, inside in zip(ids, projected, valid) if inside}
    if mapped_officials is not None:
        start = len(ids)
        end = start + len(official_boxes)
        mapped_officials.extend(projected[start:end][valid[start:end]])
    return players, projected[-1] if ball is not None and valid[-1] else None


def pitch_links(frame, tracks, focus, tactical):
    if focus is None or len(tracks) < 2:
        return [], "WAITING FOR TRACKS"
    players = tactical[0] if tactical is not None else {}
    if focus in players:
        distances = [(key,float(np.linalg.norm(point-players[focus])))
                     for key,point in players.items() if key != focus]
        if distances:
            return sorted(distances,key=lambda pair: pair[1])[:3], "ESTIMATED SPACING / 105 x 68 m TEMPLATE"
    feet = {key: np.asarray(((a+c)/2,d)) for key,(a,b,c,d) in tracks.items()}
    distances = [(key,float(np.linalg.norm(point-feet[focus])))
                 for key,point in feet.items() if key != focus]
    return [(key,None) for key,distance in sorted(distances,key=lambda pair: pair[1])[:3]
            if distance < .23*np.hypot(*frame.shape[:2])], "CAMERA VIEW / METERS UNAVAILABLE"



def football_roles(names):
    items = names.items() if hasattr(names, "items") else enumerate(names)
    players, officials = set(), set()
    for key, label in items:
        role = str(label).lower().replace("-", "").replace("_", "").replace(" ", "")
        if role in {"player", "goalkeeper", "outfieldplayer"}:
            players.add(int(key))
        elif role in {"referee", "official", "assistantreferee"}:
            officials.add(int(key))
    if not players:
        raise ValueError(f"Expected a football detector with player classes. Found {names}")
    return players, officials



def touches_pitch(frame, box):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    x = round((x1 + x2) / 2)
    y = round(y2)
    r = max(4, round((y2-y1) * .22))
    turf = frame[max(0,y-r//2):min(h,y+r+1), max(0,x-r):min(w,x+r+1)]
    if not turf.size:
        return False
    b, g, red = np.moveaxis(turf.astype(np.float32), 2, 0)
    return np.mean((g > red * 1.06) & (g > b * 1.08) & (g > 32)) >= .32


def overlaps_person(box, others):
    a, b, c, d = box
    for x, y, z, t in others:
        overlap = max(0, min(c,z)-max(a,x)) * max(0, min(d,t)-max(b,y))
        union = (c-a)*(d-b) + (z-x)*(t-y) - overlap
        if union > 0 and overlap / union >= .42:
            return True
    return False


def additional_people(frame, model, device, existing):
    height, width = frame.shape[:2]
    margin = max(1, width // 16)
    mid = width // 2
    candidates = []
    for left, right in ((0,min(width,mid+margin)), (max(0,mid-margin),width)):
        crop = frame[:, left:right]
        result = model.predict(crop, device=device, classes=[0], imgsz=1280,
                               conf=.30, verbose=False)[0]
        boxes = result.boxes
        if boxes is None:
            continue
        for local, score in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()):
            if not np.isfinite(local).all():
                continue
            if (left and local[0] < 2) or (right < width and local[2] > right-left-2):
                continue
            box = local + np.array([left, 0, left, 0])
            if box[2] > box[0] and box[3] > box[1] and touches_pitch(frame, box):
                candidates.append((float(score), box))
    accepted = []
    occupied = list(existing)
    for _, box in sorted(candidates, key=lambda item: -item[0]):
        if not overlaps_person(box, occupied):
            accepted.append(box)
            occupied.append(box)
    return accepted

def coverage_marks(detected, officials, tracked):
    # ByteTrack returns a subset of the input detections with their original boxes.
    assigned = {tuple(box) for box in tracked.xyxy}
    pending = [box for box, score in zip(detected.xyxy, detected.confidence if len(detected.xyxy) else ())
               if score >= .25 and tuple(box) not in assigned]
    refs = [box for box, score in zip(officials.xyxy, officials.confidence if len(officials.xyxy) else ())
            if score >= .30]
    return pending, refs


def draw_coverage(replay, project):
    for boxes, color, tag in ((replay.pending_boxes, (95, 201, 249), "?"),
                              (replay.official_boxes, OFFICIAL_BLUE, "REF"),
                              (replay.uncertain_official_boxes, GREY, "?"),
                              (replay.extra_boxes, (235, 235, 235), "P")):
        for box in boxes:
            if not np.isfinite(box).all():
                continue
            a, b = project(box[:2]), project(box[2:])
            for ink, thickness in ((DARK, 4), (color, 2)):
                cv2.rectangle(replay.canvas, replay.point(*a), replay.point(*b),
                              ink, thickness * replay.k, cv2.LINE_AA)
            origin = (a[0], max(120, a[1] - 4))
            replay.text(tag, origin, DARK, .52, 4)
            replay.text(tag, origin, color, .52, 1)


def render(source,target,mode,device,density,spacing,limit,progress):
    player = YOLO(str(DATA/"football-player-detection.pt"))
    player_roles, official_roles = football_roles(player.names)
    goalkeeper_roles = {key for key in player_roles
                        if str(player.names[key]).lower().replace("_", "").replace("-", "").replace(" ", "")
                        == "goalkeeper"}
    person_model = YOLO(DETAIL["Skeleton"])
    pitch = YOLO(str(DATA/"football-pitch-detection.pt")) if spacing or mode != "Boxes" else None
    config = SoccerPitchConfiguration(length=10500,width=6800,penalty_box_width=4032,penalty_box_length=1650)
    vertices = np.asarray(config.vertices,np.float32)/100
    models = [(name,YOLO(DETAIL[name])) for name in DETAIL if mode in (name,"Combined")]
    models.reverse()  # Paint the silhouettes before the skeletons.
    video = cv2.VideoCapture(str(source))
    writer, focus, previous = None, None, None
    rows = []
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not video.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Use a readable H.264 MP4.")
        tracker = sv.ByteTrack(frame_rate=max(1,round(fps)),minimum_consecutive_frames=3)
        ball_carrier = BallCarrier(device, fps)
        frames = max(1,int(fps*limit))
        replay = Replay(density,mode)
        for index in range(frames):
            ok,frame = video.read()
            if not ok:
                break
            thumbnail = cv2.resize(frame,(32,18)).astype(np.float32)
            if previous is not None and np.abs(thumbnail-previous).mean() > 55:
                tracker.reset()
                replay.pitch_paths.clear()
                ball_carrier.reset()
            previous = thumbnail
            size = min(1920, max(1280, 32 * math.ceil(max(frame.shape[:2]) / 32)))
            result = player.predict(frame, device=device, imgsz=size, conf=.15, verbose=False)[0]
            people = sv.Detections.from_ultralytics(result)
            detected = people[np.isin(people.class_id, list(player_roles))]
            officials = people[np.isin(people.class_id, list(official_roles))]
            tracked = tracker.update_with_detections(detected)
            replay.pending_boxes, referee_candidates = coverage_marks(detected, officials, tracked)
            goalkeepers = detected.xyxy[np.isin(detected.class_id, list(goalkeeper_roles))]
            replay.official_boxes = []
            replay.uncertain_official_boxes = []
            for box in referee_candidates:
                if not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
                    continue
                if overlaps_person(box, goalkeepers):
                    replay.uncertain_official_boxes.append(box)
                else:
                    replay.official_boxes.append(box)
            replay.extra_boxes = additional_people(frame, person_model, device,
                [*tracked.xyxy, *replay.pending_boxes, *referee_candidates])
            ids = tracked.tracker_id if tracked.tracker_id is not None else []
            h,w = frame.shape[:2]
            tracks = {int(key): np.clip(box,0,[w-1,h-1,w-1,h-1]) for key,box in zip(ids,tracked.xyxy)
                      if key >= 0 and np.isfinite(box).all() and box[2] > box[0] and box[3] > box[1]}
            focus, ball, carrier_status = ball_carrier.update(frame, tracks)
            detail = [(name,model.predict(frame,device=device,imgsz=1280,classes=[0],verbose=False)[0])
                      for name,model in models if tracks]
            replay.mapped_officials = []
            tactical = None
            if pitch is not None:
                tactical = project_tactical(
                    frame, tracks, ball, pitch, vertices, device,
                    official_boxes=replay.official_boxes, mapped_officials=replay.mapped_officials,
                )
            links, state = pitch_links(frame, tracks, focus, tactical) if spacing and focus is not None else ([], "")
            picture = replay.draw(
                frame, detail, tracks, focus, links, state, index/fps, ball, carrier_status, tactical=tactical
            )
            if writer is None:
                writer = imageio_ffmpeg.write_frames(str(target),(1920*density,1080*density),fps=fps,codec="libx264",
                    pix_fmt_in="bgr24",macro_block_size=1,quality=None,
                    output_params=["-crf","17","-preset","fast","-threads","4","-movflags","+faststart"])
                writer.send(None)
            writer.send(picture.tobytes())
            rows.append({"seconds": round(index/fps,3),"focus_track":focus,"visible_tracks":len(tracks),
                         "carrier_status":carrier_status,"spacing_status":state,"links": " | ".join(f"#{key}" if value is None else f"#{key}: {value:.2f} m" for key,value in links)})
            rows[-1].update(player_detections=len(detected), pending_player_boxes=len(replay.pending_boxes), referee_boxes=len(replay.official_boxes), additional_person_boxes=len(replay.extra_boxes))
            rows[-1].update(
                players_below_20=len(tracks) < 20,
                mapped_referee_boxes=len(replay.mapped_officials),
                uncertain_referee_boxes=len(replay.uncertain_official_boxes),
            )
            if index % 12 == 0:
                progress(min(.99,(index+1)/frames),f"Rendered {index+1} frames")
    finally:
        video.release()
        if writer is not None:
            writer.close()
    if not rows or not target.exists() or not target.stat().st_size:
        raise ValueError("No playable replay was produced.")
    check = cv2.VideoCapture(str(target))
    try:
        readable = check.isOpened() and check.read()[0]
    finally:
        check.release()
    if not readable:
        raise ValueError("The replay could not be decoded. Try a lower export resolution.")
    low_coverage = sum(row["players_below_20"] for row in rows)
    print(f"Match Review: below 20 confirmed players in {low_coverage}/{len(rows)} "
          f"frames ({low_coverage / len(rows):.1%}).", flush=True)
    return rows


def main():
    st.set_page_config(page_title="Football Broadcast Studio",layout="wide")
    st.title("Football Broadcast Studio")
    left,right = st.columns([1,3])
    with left:
        clip = st.file_uploader("Match footage",type=["mp4","mov"])
        mode = st.selectbox("Right-hand view",["Tactical Pitch","Boxes","Combined","Skeleton","Silhouette"])
        resolution = st.selectbox("Export resolution",["Full HD","4K UHD","8K UHD"],index=1)
        device = st.selectbox("Processor",["CPU","Apple GPU (MPS)"])
        spacing = st.checkbox("Player spacing lines",value=True)
        limit = st.slider("Seconds to analyze",3,30,5)
        run = st.button("Analyze match",type="primary",disabled=clip is None)
    with right:
        if run:
            bar = st.progress(0,text="Loading models")
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    source = Path(tmp)/("input"+Path(clip.name).suffix.lower())
                    target = Path(tmp)/"replay.mp4"
                    source.write_bytes(clip.getbuffer())
                    density = {"Full HD":1,"4K UHD":2,"8K UHD":4}[resolution]
                    rows = render(source,target,mode,"cpu" if device=="CPU" else "mps",density,spacing,limit,
                                  lambda value,message: bar.progress(value,text=message))
                    st.session_state.replay = target.read_bytes(), rows, resolution
            except Exception as error:
                st.error(str(error))
            finally:
                bar.empty()
        if "replay" in st.session_state:
            video, rows, size = st.session_state.replay
            st.subheader(f"{size} replay")
            st.video(video)
            csv_file = io.StringIO()
            writer = csv.DictWriter(csv_file,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            st.download_button("Download MP4",video,"football-replay.mp4","video/mp4")
            st.download_button("Download tracking evidence",csv_file.getvalue(),"football-evidence.csv","text/csv")
        else:
            st.info("Upload a match clip and select Analyze match.")

if __name__ == "__main__":
    main()
