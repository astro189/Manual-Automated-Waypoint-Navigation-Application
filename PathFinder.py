"""Legacy Phase-2 path finder entry point updated with workspace-relative paths."""

from pathlib import Path
from queue import PriorityQueue
import time

import cv2
import numpy as np

from Get_world_coords import Get_World_Coords
from mawna.planner.astar_planner import detect_aruco_markers

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_MAP_PATH = REPO_ROOT / "Photos" / "Final_Map1.png"


class Spot:
    def __init__(self, x, y, w, h, id):
        self.x = x
        self.y = y
        self.h = h
        self.w = w
        self.id = id
        self.neighbors = []
        self.centre = (x + w / 2, y + h / 2)
        self.edge_score = 1


def findArucoMarkers(img):
    return detect_aruco_markers(img, draw=True)


def PathCost(current, neighbor):
    Turn_Cost = 0
    if current == neighbor:
        Turn_Cost = 0
    elif current == "F" or current == "B":
        if neighbor == "L" or neighbor == "R":
            Turn_Cost = 500
        else:
            Turn_Cost = 1000
    elif current == "L" or current == "R":
        if neighbor == "F" or neighbor == "B":
            Turn_Cost = 500
        else:
            Turn_Cost = 1000
    return Turn_Cost + 116


def run_legacy_pathfinder(map_path: Path = DEFAULT_MAP_PATH, goal_id: int = None, show_gui: bool = True):
    img = cv2.imread(str(map_path))
    if img is None:
        raise FileNotFoundError(f"Map image not found: {map_path}")

    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    imgCanny = cv2.Canny(imgGray, 255, 255)
    coord_aruco, arucoFound, aruco_center = findArucoMarkers(img)

    minContours = []
    contours, _ = cv2.findContours(imgCanny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    b = 0
    c = []
    idx = 0
    for contour in contours:
        if cv2.contourArea(contour) > 50:
            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.1 * perimeter, True)
            x, y, w, h = cv2.boundingRect(approx)
            cv2.putText(
                img,
                str(idx),
                (x + (w // 2), y + (h // 2)),
                cv2.FONT_HERSHEY_TRIPLEX,
                1,
                (255, 0, 0),
                2,
                cv2.FILLED,
            )
            minContours.append(approx)
            c.append((x, y))
            idx += 1

    for i_c, l in enumerate(c):
        if coord_aruco == l:
            b = i_c
    total = idx
    begin = b

    spots = []
    w_all = []
    h_all = []
    for cell_id, cnt in enumerate(minContours):
        x, y, w, h = cv2.boundingRect(cnt)
        w_all.append(w)
        h_all.append(h)
        spots.append(Spot(x, y, w, h, cell_id))

    w_av = sum(w_all) / total
    h_av = sum(h_all) / total
    for spot in spots:
        for i_cnt, cnt in enumerate(minContours):
            if cv2.pointPolygonTest(cnt, (spot.centre[0] + w_av, spot.centre[1]), False) == 1:
                spot.neighbors.append((i_cnt, "R"))
            elif cv2.pointPolygonTest(cnt, (spot.centre[0] - w_av, spot.centre[1]), False) == 1:
                spot.neighbors.append((i_cnt, "L"))
            elif cv2.pointPolygonTest(cnt, (spot.centre[0], spot.centre[1] + h_av), False) == 1:
                spot.neighbors.append((i_cnt, "B"))
            elif cv2.pointPolygonTest(cnt, (spot.centre[0], spot.centre[1] - h_av), False) == 1:
                spot.neighbors.append((i_cnt, "F"))

    corner = None
    for spot in spots:
        if len(spot.neighbors) < 4:
            spot.edge_score = 1000
            corner = True
        else:
            if corner:
                spot.edge_score = 500
            corner = False

    Map = cv2.resize(img, (1500, 800))
    if show_gui:
        cv2.imshow("Map", Map)
        cv2.waitKey(0)

    if goal_id is None:
        goal_id = int(input("\n\nEnter Final Point: "))

    end = spots[goal_id]
    hue = [abs(s.centre[0] - end.centre[0]) + abs(s.centre[1] - end.centre[1]) for s in spots]

    count = 0
    open_set = PriorityQueue()
    open_set.put((0, count, (begin, "F")))
    came_from = {begin: None}
    g_score = {spot_i: float("inf") for spot_i in range(len(spots))}
    g_score[begin] = 0
    f_score = {spot_i: float("inf") for spot_i in range(len(spots))}
    f_score[begin] = abs(spots[0].centre[0] - spots[goal_id].centre[0]) + abs(
        spots[0].centre[1] - spots[goal_id].centre[1]
    )
    open_set_hash = {begin}
    weight = 1.5

    while not open_set.empty():
        node = open_set.get()[2]
        current, current_direction = node[0], node[1]
        cv2.rectangle(
            img,
            (spots[current].x, spots[current].y),
            (spots[current].x + spots[current].w, spots[current].y + spots[current].h),
            (0, 255, 0),
            thickness=cv2.FILLED,
        )
        open_set_hash.remove(current)
        if current == goal_id:
            break
        for neighbor in spots[current].neighbors:
            temp_g_score = g_score[current] + PathCost(current_direction, neighbor[1])
            if temp_g_score < g_score[neighbor[0]]:
                came_from[neighbor[0]] = current
                g_score[neighbor[0]] = temp_g_score
                if temp_g_score < hue[neighbor[0]]:
                    f_score[neighbor[0]] = temp_g_score + hue[neighbor[0]] + spots[neighbor[0]].edge_score
                else:
                    f_score[neighbor[0]] = (
                        (temp_g_score + (2 * weight - 1) * hue[neighbor[0]]) / weight
                        + spots[neighbor[0]].edge_score
                    )
                if neighbor[0] not in open_set_hash:
                    count += 1
                    open_set.put((f_score[neighbor[0]], count, (neighbor[0], neighbor[1])))
                    open_set_hash.add(neighbor[0])

    path_to_traverse = []
    nodes = []
    current = goal_id
    while came_from[current] is not None:
        nodes.append(came_from[current])
        current = came_from[current]
    for n_id in nodes:
        cv2.rectangle(
            img,
            (spots[n_id].x, spots[n_id].y),
            (spots[n_id].x + spots[n_id].w, spots[n_id].y + spots[n_id].h),
            (0, 130, 255),
            thickness=cv2.FILLED,
        )
        path_to_traverse.append([spots[n_id].x + spots[n_id].w // 2, spots[n_id].y + spots[n_id].h // 2])

    if aruco_center is not None:
        path_to_traverse.append(list(aruco_center))
    real_path = Get_World_Coords(path_to_traverse, image_shape=img.shape)
    imgFinal = cv2.resize(img, (1500, 800))
    return real_path, imgFinal


if __name__ == "__main__":
    real_path, imgFinal = run_legacy_pathfinder(show_gui=True)
    print(real_path)
    out_path = REPO_ROOT / "Photos" / "output.png"
    cv2.imwrite(str(out_path), imgFinal)
    cv2.imshow("Contour Detection", imgFinal)
    cv2.waitKey(0)
