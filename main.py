import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.colors as mcolors

# 1. ГЕОМЕТРИЯ (в метрах)

W = 0.200
H = 0.040
n_x = 20
n_y = 10

coords = []
index_map = {}

for j in range(n_y + 1):
    for i in range(n_x + 1):
        # Вычисляем координаты узлов
        x = i * W / n_x
        y = j * H / n_y
        # Коррозия: не создаём узлы (i, j), если они на верхних гранях в центре
        if abs(y - H) < 0.005 and (abs(x - 0.090) < 1e-9 or abs(x - 0.100) < 1e-9 or abs(x - 0.110) < 1e-9):
            continue
        #Запоминаем индексы узлов
        index_map[(i, j)] = len(coords)
        coords.append([x, y])

nodes = np.array(coords)
n_nodes = len(nodes)

# 2. ТРИАНГУЛЯЦИЯ
elements = []
coords_list = list(coords)

for j in range(n_y):
    for i in range(n_x):
        # 1. Моделируем трещины (вырезаем ячейки)
        cx = (i + 0.5) * W / n_x
        cy = (j + 0.5) * H / n_y
        if (50.0 <= cx * 1000 <= 60.0 or 160.0 <= cx * 1000 <= 170.0) and (20.0 <= cy * 1000 <= 40.0):
            continue

        # 2. Проверяем наличие 4-х базовых углов ячейки
        n0 = index_map.get((i, j))  # левый нижний
        n1 = index_map.get((i + 1, j))  # правый нижний
        n2 = index_map.get((i, j + 1))  # левый верхний
        n3 = index_map.get((i + 1, j + 1))  # правый верхний

        # Если ячейка полностью целая (Обычная зона)
        if n0 is not None and n1 is not None and n2 is not None and n3 is not None:
            n_center = len(coords_list)
            coords_list.append([cx, cy])  # Создаем центр только для целой ячейки

            elements.append([n0, n1, n_center])
            elements.append([n1, n3, n_center])
            elements.append([n3, n2, n_center])
            elements.append([n2, n0, n_center])

        # Если зона коррозии (Строим скосы без создания центральных узлов)
        else:
            # Скругление слева: есть левый верхний узел, левый нижний, правый нижний
            if n2 is not None and n0 is not None and n1 is not None:
                elements.append([n2, n0, n1])  # Треугольник из узлов формирует наклонный берег

            # Скругление справа: есть левый нижний узел, правый нижний, правый верхний
            elif n0 is not None and n1 is not None and n3 is not None:
                elements.append([n0, n1, n3])  # Треугольник из узлов формирует наклонный берег

nodes = np.array(coords_list)
n_nodes = len(nodes)

# 3. МАТЕРИАЛ И ПАРАМЕТРЫ (СИ)

E = 200e9
nu = 0.3
t = 0.001
force = 30000

# 4. ФУНКЦИИ МКЭ

def compute_local_stiffness_triangle(node1, node2, node3, E, nu, t):
    x1, y1 = node1
    x2, y2 = node2
    x3, y3 = node3

    area = 0.5 * abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))

    b1 = y2 - y3; b2 = y3 - y1; b3 = y1 - y2
    c1 = x3 - x2; c2 = x1 - x3; c3 = x2 - x1

    D = (E / (1 - nu ** 2)) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])

    B = np.zeros((3, 6))
    B[0, 0] = b1; B[0, 2] = b2; B[0, 4] = b3
    B[1, 1] = c1; B[1, 3] = c2; B[1, 5] = c3
    B[2, 0] = c1; B[2, 1] = b1; B[2, 2] = c2; B[2, 3] = b2; B[2, 4] = c3; B[2, 5] = b3
    B = B / (2 * area)

    Ke = t * area * (B.T @ D @ B)
    return Ke, area, B, D


def assemble_global_stiffness(nodes, elements, E, nu, t):
    n_nodes = len(nodes)
    n_dof = 2 * n_nodes
    K_global = np.zeros((n_dof, n_dof))
    dof_map = np.zeros((n_nodes, 2), dtype=int) # Хранит глобальные индексы всех узлов

    for i in range(n_nodes):
        dof_map[i, 0] = 2 * i
        dof_map[i, 1] = 2 * i + 1

    local_matrices = []
    for elem in elements:
        coords = [nodes[node] for node in elem]     # Получаем координаты узлов текущего треугольника
        Ke, area, B, D = compute_local_stiffness_triangle(coords[0], coords[1], coords[2], E, nu, t)
        local_matrices.append({'nodes': elem, 'area': area, 'matrix': Ke, 'B': B, 'D': D})

        for i, node_i in enumerate(elem):        #node_i это номер узла треугольника (порядковый)
            for j, node_j in enumerate(elem):    #node_j это номер узла треугольника (порядковый)
                for dof_i in range(2):           #dof_i это глобальный индекс узла node_i (i * 2)
                    for dof_j in range(2):       #dof_j это глобальный индекс узла node_j (i * 2 + 1)
                        global_i = dof_map[node_i, dof_i]
                        global_j = dof_map[node_j, dof_j]
                        K_global[global_i, global_j] += Ke[2 * i + dof_i, 2 * j + dof_j]

    return K_global, dof_map, local_matrices


def apply_boundary_conditions(K, F, fixed_dofs):
    K_mod = K.copy()
    F_mod = F.copy()
    for idx in fixed_dofs:
        K_mod[idx, :] = 0    #обнуляется строка матрицы жёсткости
        K_mod[:, idx] = 0    #обнуляется столбец матрицы жёсткости
        K_mod[idx, idx] = 1  #на диагональ ставится единица
        F_mod[idx] = 0       #обнуляется соответствующая сила в векторе F
    return K_mod, F_mod


def compute_stresses(local_matrices, U, dof_map):
    stresses = []
    for lm in local_matrices:
        elem = lm['nodes']
        B = lm['B']
        D = lm['D']
        u_elem = np.array([U[dof_map[elem[0], 0]], U[dof_map[elem[0], 1]],
                           U[dof_map[elem[1], 0]], U[dof_map[elem[1], 1]],
                           U[dof_map[elem[2], 0]], U[dof_map[elem[2], 1]]])
        epsilon = B @ u_elem
        sigma = D @ epsilon
        stresses.append({'index': elem, 'sigma_x': sigma[0], 'sigma_y': sigma[1], 'tau_xy': sigma[2]})
    return stresses

# 5. ВИЗУАЛИЗАЦИЯ

def plot_mesh(nodes, elements):
    fig, ax = plt.subplots(figsize=(14, 6))
    nodes_mm = nodes * 1000

    for elem in elements:
        tri = patches.Polygon(nodes_mm[elem], closed=True, fill=False, edgecolor='blue', linewidth=1.5)
        ax.add_patch(tri)

    for i, (x, y) in enumerate(nodes_mm):
        ax.plot(x, y, 'ko', markersize=4)
        ax.text(x + 0.5, y + 0.5, str(i), fontsize=8, fontweight='bold')

    ax.set_xlim(-30, 230)
    ax.set_ylim(-15, 50)
    ax.set_aspect('equal')
    ax.set_xlabel("X, мм")
    ax.set_ylabel("Y, мм")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_deformation(nodes, elements, U, stresses, force_nodes, force_value):
    fig, ax = plt.subplots(figsize=(14, 7))
    nodes_mm = nodes * 1000
    real_displacements = U.reshape(-1, 2) * 1000
    deformed_nodes = nodes_mm + real_displacements

    for elem in elements:
        ax.add_patch(patches.Polygon(nodes_mm[elem], closed=True, fill=False, edgecolor='blue', linewidth=1, linestyle='--', alpha=0.7))
        ax.add_patch(patches.Polygon(deformed_nodes[elem], closed=True, fill=False, edgecolor='red', linewidth=1.5))

    ax.plot(nodes_mm[:, 0], nodes_mm[:, 1], 'bo', markersize=4, label='Исходный', alpha=0.7)
    ax.plot(deformed_nodes[:, 0], deformed_nodes[:, 1], 'rs', markersize=4, label='Деформированный')

    for orig, defo in zip(nodes_mm, deformed_nodes):
        ax.arrow(orig[0], orig[1], (defo[0] - orig[0]), (defo[1] - orig[1]), head_width=0.3, head_length=0.5, fc='green', ec='green', alpha=0.7)

    # Находим центральные узлы на левом и правом торцах (по высоте)
    left_center_idx = min([i for i in force_nodes if abs(nodes_mm[i][0]) < 1e-6],
                          key=lambda i: abs(nodes_mm[i][1] - H*1000/2), default=None)
    right_center_idx = min([i for i in force_nodes if abs(nodes_mm[i][0] - 200) < 1e-6],
                           key=lambda i: abs(nodes_mm[i][1] - H*1000/2), default=None)

    for node_idx in force_nodes:
        node_pos = nodes_mm[node_idx]
        # Левая сторона (X = 0)
        if abs(node_pos[0]) < 1e-6:
            ax.arrow(node_pos[0], node_pos[1], -5, 0, head_width=1, head_length=1, fc='orange', ec='orange', linewidth=3)
            # Подпись только у центрального узла
            if node_idx == left_center_idx:
                ax.text(node_pos[0] - 7, node_pos[1], f"F = {force_value} Н", fontsize=10, fontweight='bold', ha='right', va='center')
        # Правая сторона (X = 200)
        elif abs(node_pos[0] - 200) < 1e-6:
            ax.arrow(node_pos[0], node_pos[1], 5, 0, head_width=1, head_length=1, fc='orange', ec='orange', linewidth=3)
            # Подпись только у центрального узла
            if node_idx == right_center_idx:
                ax.text(node_pos[0] + 7, node_pos[1], f"F = {force_value} Н", fontsize=10, fontweight='bold', ha='left', va='center')

    ax.set_xlim(-30, 230)
    ax.set_ylim(-15, 50)
    ax.set_aspect('equal')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), fontsize=10, frameon=True)
    ax.grid(True, alpha=0.3)
    plt.show()


def plot_deformation_with_stresses(nodes, elements, U, stresses, force_nodes, force_value):
    fig, ax = plt.subplots(figsize=(14, 7))
    nodes_mm = nodes * 1000
    real_displacements = U.reshape(-1, 2) * 1000
    deformed_nodes = nodes_mm + real_displacements

    # 1. Рисуем ТОЛЬКО деформированную сетку (тонкие линии для контура)
    for elem in elements:
        ax.add_patch(patches.Polygon(deformed_nodes[elem], closed=True,
                                     fill=False, edgecolor='red', linewidth=1.5, alpha=0.8))

    ax.plot(deformed_nodes[:, 0], deformed_nodes[:, 1], 'rs', markersize=4, label='Деформированный')

    # 2. Заливаем элементы цветом (на деформированной геометрии)
    vals = np.array([s['sigma_x'] for s in stresses]) / 1e6
    polys = [deformed_nodes[s['index']] for s in stresses]  # <-- ИСПОЛЬЗУЕМ deformed_nodes!

    bwr = LinearSegmentedColormap.from_list('bwr_custom', [
        '#08306b', '#4292c6', '#c6dbef', '#ffffff', '#fcbba1', '#fb6a4a', '#67000d'
    ])

    vmax = np.percentile(vals, 95)
    norm = mcolors.Normalize(vmin=-vmax, vmax=vmax)

    pc = PolyCollection(polys, array=vals, cmap=bwr, norm=norm,
                        edgecolors='none', alpha=0.9)  # убрали черные обводки
    ax.add_collection(pc)

    cbar = fig.colorbar(pc, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label('σx, МПа', fontsize=10)

    # 3. Стрелки сил (привязываем к деформированным узлам)
    left_center_idx = min([i for i in force_nodes if abs(nodes_mm[i][0]) < 1e-6],
                          key=lambda i: abs(nodes_mm[i][1] - H * 1000 / 2), default=None)
    right_center_idx = min([i for i in force_nodes if abs(nodes_mm[i][0] - 200) < 1e-6],
                           key=lambda i: abs(nodes_mm[i][1] - H * 1000 / 2), default=None)

    for node_idx in force_nodes:
        node_pos = deformed_nodes[node_idx]  # <-- стрелки на деформированных узлах
        if abs(node_pos[0]) < 5:  # левая сторона (с допуском, т.к. уехала)
            ax.arrow(node_pos[0] - 2, node_pos[1], -5, 0, head_width=1, head_length=1,
                     fc='orange', ec='orange', linewidth=3)
            if node_idx == left_center_idx:
                ax.text(node_pos[0] - 9, node_pos[1], f"F = {force_value} Н",
                        fontsize=10, fontweight='bold', ha='right', va='center')
        elif abs(node_pos[0] - 200) < 10:  # правая сторона
            ax.arrow(node_pos[0] + 2, node_pos[1], 5, 0, head_width=1, head_length=1,
                     fc='orange', ec='orange', linewidth=3)
            if node_idx == right_center_idx:
                ax.text(node_pos[0] + 9, node_pos[1], f"F = {force_value} Н",
                        fontsize=10, fontweight='bold', ha='left', va='center')

    ax.set_xlim(-35, 235)
    ax.set_ylim(-15, 50)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    plt.show()

# 6. ЗАПУСК

if __name__ == "__main__":
    print("МКЭ: Профиль трубы с коррозией и трещинами (триангуляция по ячейкам)")

    plot_mesh(nodes, elements)

    K_global, dof_map, local_matrices = assemble_global_stiffness(nodes, elements, E, nu, t)

    # Считаем количество узлов на левой и правой гранях
    left_nodes = [i for i, (x, y) in enumerate(nodes) if abs(x) < 1e-9]
    right_nodes = [i for i, (x, y) in enumerate(nodes) if abs(x - W) < 1e-9]

    n_left = len(left_nodes)
    n_right = len(right_nodes)

    # Делим силу поровну между узлами
    F = np.zeros(2 * len(nodes))
    for i in left_nodes:
        F[2 * i] = -force / n_left
    for i in right_nodes:
        F[2 * i] = force / n_right

    print(f"Узлов слева: {n_left}, сила на узел: {force / n_left:.1f} Н")
    print(f"Узлов справа: {n_right}, сила на узел: {force / n_right:.1f} Н")

    # Граничные условия: жестко фиксируем два узла
    # по обеим осям (X и Y)
    fixed_dofs = []
    for i, (x, y) in enumerate(nodes):
        # Узел: (X = 100 мм, Y = 16 мм)
        if abs(x - 0.100) < 1e-6 and abs(y - 0.016) < 1e-6:
            fixed_dofs.extend([2 * i, 2 * i + 1])
        # Узел: (X = 100 мм, Y = 20 мм)
        if abs(x - 0.100) < 1e-6 and abs(y - 0.020) < 1e-6:
            fixed_dofs.extend([2 * i, 2 * i + 1])

    print(f"Закреплённые степени свободы: {fixed_dofs}")

    K_mod, F_mod = apply_boundary_conditions(K_global, F, fixed_dofs)

    print("Решаем систему...")
    U = np.linalg.solve(K_mod, F_mod)

    stresses = compute_stresses(local_matrices, U, dof_map)

    print("\n" + "="*60)
    print("РЕЗУЛЬТАТЫ РАСЧЕТА")
    print("="*60)

    # --- Вывод перемещений по узлам ---
    print("\nПЕРЕМЕЩЕНИЯ УЗЛОВ (м):")
    print("-" * 70)
    print(f"{'Узел':<6} | {'Ux (м)':<15} | {'Uy (м)':<15} | {'|U| (м)':<15}")
    print("-" * 70)

    max_disp = 0
    max_node = 0
    for i in range(len(nodes)):
        ux = U[2 * i]
        uy = U[2 * i + 1]
        disp = np.sqrt(ux ** 2 + uy ** 2)
        print(f"{i:<6} | {ux:<15.6e} | {uy:<15.6e} | {disp:<15.6e}")
        if disp > max_disp:
            max_disp = disp
            max_node = i
    print("-" * 70)

    # --- Вывод напряжений по элементам ---
    print("\nНАПРЯЖЕНИЯ В ЭЛЕМЕНТАХ (Па):")
    print("-" * 90)
    print(f"{'Элемент':<25} | {'σx (Па)':<15} | {'σy (Па)':<15} | {'τxy (Па)':<15}")
    print("-" * 90)
    for s in stresses:
        elem_str = f"[{s['index'][0]},{s['index'][1]},{s['index'][2]}]"
        print(f"{elem_str:<25} | {s['sigma_x']:<15.4e} | {s['sigma_y']:<15.4e} | {s['tau_xy']:<15.4e}")
    print("-" * 90)

    # Вывод максимального перемещения
    print(f"\nМАКСИМАЛЬНОЕ ПЕРЕМЕЩЕНИЕ: {max_disp:.4e} м ({max_disp * 1000:.2f} мм)")
    print(f"В узле: {max_node}")

    # --- Поиск максимального напряжения ---
    max_sigma = max(stresses, key=lambda x: abs(x['sigma_x']))
    print(f"\nМАКСИМАЛЬНОЕ НАПРЯЖЕНИЕ σx: {max_sigma['sigma_x']:.4e} Па")
    print(f"В элементе с узлами: {max_sigma['index']}")
    print("="*60 + "\n")

    force_nodes = [i for i, (x, y) in enumerate(nodes) if abs(x) < 1e-9 or abs(x - W) < 1e-9]
    plot_deformation(nodes, elements, U, stresses, force_nodes, force)
    plot_deformation_with_stresses(nodes, elements, U, stresses, force_nodes, force)