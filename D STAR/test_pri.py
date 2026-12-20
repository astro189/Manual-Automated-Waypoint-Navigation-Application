import pygame
import sys
import random
import numpy as  np
from priorityQueue import PriorityQueue
import time

# Initialize Pygame
pygame.init()

# Constants
WIDTH, HEIGHT = 800, 600
CELL_SIZE = 20
GRID_WIDTH, GRID_HEIGHT = WIDTH // CELL_SIZE, HEIGHT // CELL_SIZE
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GRAY = (200, 200, 200)
FONT_COLOR = (0, 0, 255)
FONT_SIZE = 5
FONT_NAME = pygame.font.get_default_font()

start_node= (0, 0)
goal_node=(25, 35)
goal_opening=(24, 35)
start_opening=(1, 1)
No_obstacles=300
obstacles=[]

i=0
while i != No_obstacles:
    x=random.randint(0, GRID_HEIGHT-1)
    y=random.randint(0, GRID_WIDTH-1)

    if (x, y) not in [start_node, goal_node, start_opening, goal_opening]:
        if (x, y) not in obstacles:
            obstacles.append((x,y))
            i+=1

# Create the screen
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Editable Map")

font = pygame.font.Font(FONT_NAME, FONT_SIZE)

# Create a 2D array to represent the map grid
grid = [[0 for _ in range(GRID_WIDTH)] for _ in range(GRID_HEIGHT)]

#Generating initial obstacles

for i in range(No_obstacles):
        row, col = obstacles[i]
        grid[row][col] = (grid[row][col] + 1) % 2

        for row in range(GRID_HEIGHT):
            for col in range(GRID_WIDTH):
                rect = pygame.Rect(col * CELL_SIZE, row * CELL_SIZE, CELL_SIZE, CELL_SIZE)
                color = BLACK if grid[row][col] == 1 else WHITE
                pygame.draw.rect(screen, color, (col * CELL_SIZE, row * CELL_SIZE, CELL_SIZE, CELL_SIZE))
                pygame.draw.rect(screen, GRAY, (col * CELL_SIZE, row * CELL_SIZE, CELL_SIZE, CELL_SIZE), 1)

                text_surface = font.render(f"({row}, {col})", True, FONT_COLOR)
                text_rect = text_surface.get_rect(center=rect.center)
                screen.blit(text_surface, text_rect)

# running = True
# while running:
#     # Handle events

#     for event in pygame.event.get():
#         if event.type == pygame.QUIT:
#             running = False
#         elif event.type == pygame.MOUSEBUTTONDOWN:
#             # Get mouse position
#             x, y = pygame.mouse.get_pos()
#             # Convert mouse position to grid coordinates
#             row, col = y // CELL_SIZE, x // CELL_SIZE
#             # Toggle cell state
#             grid[row][col] = (grid[row][col] + 1) % 2

#     # Clear the screen
#     screen.fill(WHITE)

#     # Draw grid
#     for row in range(GRID_HEIGHT):
#         for col in range(GRID_WIDTH):
#             color = BLACK if grid[row][col] == 1 else WHITE
#             pygame.draw.rect(screen, color, (col * CELL_SIZE, row * CELL_SIZE, CELL_SIZE, CELL_SIZE))
#             pygame.draw.rect(screen, GRAY, (col * CELL_SIZE, row * CELL_SIZE, CELL_SIZE, CELL_SIZE), 1)

#     # Update the display
#     pygame.display.flip()

pygame.draw.rect(screen, (255, 0, 0), (start_node[1] * CELL_SIZE, start_node[0] * CELL_SIZE, CELL_SIZE, CELL_SIZE))
pygame.draw.rect(screen, (0, 255, 0), (goal_node[1]* CELL_SIZE, goal_node[0] * CELL_SIZE, CELL_SIZE, CELL_SIZE))

#--------------------------------------------------Main Algorithm-----------------------------------------------------------------------

class Node:
     def __init__(self, pos):
          self.pos=pos
          self.g=None
          self.rhs=None
          self.neighbours=[]
          self.obstacle=False
          self.id=None

nodes=[]
i=0
for row in range(GRID_HEIGHT):
    for col in range(GRID_WIDTH):
        node=Node((row,col))
        node.id=i

        if (row, col) in obstacles:node.obstacle=True
        nodes.append(node)
        i+=1
            

Gridcol_Upper=GRID_WIDTH
Gridcol_Lower=0

Gridrow_Upper=GRID_HEIGHT
Gridrow_Lower=0

for node in nodes:
    row, col=node.pos
    for neighbour in nodes:

        #LEFT, RIGHT, TOP, TOP-LEFT, TOP-RIGHT, BOTTOM, BOTTOM-LEFT, BOTTOM-RIGHT

        if neighbour.pos==(row, col-1) and neighbour.obstacle==False:
            node.neighbours.append(neighbour)

        if neighbour.pos==(row, col+1) and neighbour.obstacle==False:
            node.neighbours.append(neighbour)

        if neighbour.pos==(row+1, col) and neighbour.obstacle==False:
            node.neighbours.append(neighbour)
        
        if neighbour.pos==(row+1, col-1) and neighbour.obstacle==False:
            node.neighbours.append(neighbour)
        
        if neighbour.pos==(row+1, col+1) and neighbour.obstacle==False:
                node.neighbours.append(neighbour)
        
        if neighbour.pos==(row-1, col) and neighbour.obstacle==False:
            node.neighbours.append(neighbour)
        
        if neighbour.pos==(row-1, col-1) and neighbour.obstacle==False:
            node.neighbours.append(neighbour)
        
        if neighbour.pos==(row-1, col+1) and neighbour.obstacle==False:
            node.neighbours.append(neighbour)
    

def focused_hue(node1, node2):
    point1= np.array(node1)
    point2= np.array(node2)
    return np.linalg.norm(point2 - point1)

def key(node):
    return [round(min(node.g, node.rhs)+focused_hue(start_node, node.pos),2), round(min(node.g, node.rhs),2)]

#Initializing goal node
count=0
U=PriorityQueue()

for node in nodes:
    if node.pos==goal_node:
        goal=node
    
    if node.pos==start_node:
        start=node.id

goal.g=float('inf')
goal.rhs=0
fn=key(goal)
U.insert(goal.id, fn)

#Initializing all nodes
for i in range(0, len(nodes)):
    if i !=goal.id:
        nodes[i].g=float('inf')
        nodes[i].rhs=float('inf')

open_list_hash={goal.id}
came_from={goal.id:None}
closed_list=[]


def C(node, succ):
    if node.id!=goal.id:

        if node.id in [succ.id+GRID_WIDTH+1, succ.id+GRID_WIDTH-1, succ.id-GRID_WIDTH+1, succ.id-GRID_WIDTH-1]:
            c=1.4
        elif node.id in [succ.id+GRID_WIDTH, succ.id-1, succ.id+1, succ.id-GRID_WIDTH]:
            c=+1
        else:
            c=float('inf')
    return c

def update_vertex(node, succ, p=False):
    if node.id!=goal.id:
        c=C(node, succ)
        temp_score=c + succ.g

        if temp_score<node.rhs:
            # if p:
            #     print(succ.id)
            node.rhs=round(temp_score, 2)
            came_from[node.id]=succ.id
        
    if node.g!=node.rhs and node.id in U.elements_track:
        fn=key(node)
        U.update(node.id, fn)
    
    elif node.g!=node.rhs and node.id not in U.elements_track:
        fn=key(node)
        U.insert(node.id, fn)

    elif node.g==node.rhs and node.id in U.elements_track:
        U.remove(node.id, U.elements_track[node.id])

#Forward Propogation
def compute_shortest_path(start):
    i=0
    closed_list=[]
    if U.is_empty():
        print(start)
        return 
    while not U.is_empty() and U.top_key()<key(nodes[start]) or nodes[start].g!=nodes[start].rhs:

        k_old=U.top_key()   
        current=U.top()
        k_new=key(nodes[current]) 
        closed_list.append(current)

        if k_new > k_old:
            U.update(current, k_new)

        #Handling non-consistent
        elif nodes[current].g>nodes[current].rhs:
            nodes[current].g=nodes[current].rhs
            U.remove(current, U.elements_track[current])

            for neighbour in nodes[current].neighbours:
                if neighbour.obstacle==False:
                    update_vertex(neighbour, nodes[current])
        
        elif nodes[current].g<nodes[current].rhs:

            nodes[current].g=float('inf')
            predecessors=[k for k in came_from.keys() if came_from[k]==nodes[current].id]
            predecessors.append(nodes[current].id)
            for predecessor in predecessors:
                pred_node=nodes[predecessor]
                pred_node.rhs=float('inf')

                for neighbour in pred_node.neighbours: #and neighbour.id not in traversed :
                        if neighbour.obstacle==False:
                            update_vertex(pred_node, neighbour,  p=True)
        
compute_shortest_path(start)

#Visualizing node expansions

for ID in closed_list:
    node=nodes[ID]
    if node.id != goal.id:
        pygame.draw.rect(screen, (100, 100, 0), (node.pos[1] * CELL_SIZE, node.pos[0] * CELL_SIZE, CELL_SIZE, CELL_SIZE))
 
#Backtracking
def backtracking(start, p=False):
    ID=start
    path=[]
    ids=[]
    pos=[]
    while came_from[ID]!=None:
        # if p:print(pos)
        ID=came_from[ID]
        node=nodes[ID]
        if goal.id!=ID:
            pygame.draw.rect(screen, (0, 0, 255), (node.pos[1] * CELL_SIZE, node.pos[0] * CELL_SIZE, CELL_SIZE, CELL_SIZE))
        path.append(node)
        ids.append(node.id)
        pos.append(node.pos)
    return pos, path

#---------------------------------------------------------Implementing D STAR----------------------------------------------------

def draw_obstacle():
   row, col = 0, 0
   for event in pygame.event.get():
       if event.type == pygame.MOUSEBUTTONDOWN:
           # Get mouse position
           x, y = pygame.mouse.get_pos()
           # Convert mouse position to grid coordinates
           row, col = y // CELL_SIZE, x // CELL_SIZE
           # Update grid and node's obstacle property
           grid[row][col] = (grid[row][col] + 1) % 2
           nodes[row * GRID_WIDTH + col].obstacle = not nodes[row * GRID_WIDTH + col].obstacle

           # Update neighbor connections
           obstructed_nodes = []
           for node in nodes:
               if node.obstacle:
                   obstructed_nodes.append(node)
               else:
                   node.neighbours = [neighbour for neighbour in node.neighbours if not neighbour.obstacle]

           for obstructed_node in obstructed_nodes:
               for neighbour in nodes:
                   if not neighbour.obstacle and obstructed_node in neighbour.neighbours:
                       neighbour.neighbours.remove(obstructed_node)

           pygame.draw.rect(screen, BLACK, (col * CELL_SIZE, row * CELL_SIZE, CELL_SIZE, CELL_SIZE))
   if (row, col) != (0, 0):
       return (row, col)

i = 0
ids, path = backtracking(start)
detected_obstacles = []
traversed = []
test = False
updated=False
temp_start=start
while path[i].id != goal.id:
   
   node = path[i]
   next_node = path[i + 1]
   updated=False

   if nodes[temp_start].rhs == float('inf'):
       test = True
       print("NO PATH EXISTS!!!!!")
       break

   detected_obstacle = draw_obstacle()

   if detected_obstacle:
       detected_obstacles.append(detected_obstacle)

   # Replanning
   if next_node.pos in detected_obstacles:
    #    print(node.pos)
    #    next_node.rhs=float('inf')
    #    fn=key(next_node)
    #    print(next_node.g, next_node.rhs)
    #    U.insert(next_node.id, fn)
        temp_start=node.id
        for vertex in next_node.neighbours:
            #print(len(vertex.neighbours))
            for j, neighbour in enumerate(vertex.neighbours):
                if neighbour.id==next_node.id:
                    vertex.neighbours.pop(j)
        #update_vertex(next_node, nodes[i+2])
        
        predecessors=[pred for pred in came_from.keys() if came_from[pred]==next_node.id]
        for pred in predecessors:
            node=nodes[pred]
            node.rhs=float('inf')
            for neighbour in node.neighbours:
                update_vertex(node, neighbour)

        last_update=nodes[came_from[node.id]]
        compute_shortest_path(start=node.id)

        new_pos, path = backtracking(start=node.id)
        path=[node]+path
        new_pos=[node.pos]+new_pos
        
        if path[0].pos!=last_update.pos:
            path=[last_update]+path
            new_pos=[last_update.pos]+new_pos
        updated=True
        i=0
   
   #if p:print(node.pos)
   pygame.draw.rect(screen, (255, 0, 255), (node.pos[1] * CELL_SIZE, node.pos[0] * CELL_SIZE, CELL_SIZE, CELL_SIZE))

   i += 1
   pygame.display.flip()
   if updated==False:
       time.sleep(1)

# Reset the traversed list
traversed = []

running = True
while running:
   for event in pygame.event.get():
       if event.type == pygame.QUIT:
           running = False
   pygame.display.flip()

# Quit Pygame
pygame.quit()
sys.exit()