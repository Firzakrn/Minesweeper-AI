import time
import math
import os
import random
import cv2
import numpy as np
import mss
import pyautogui
import keyboard
import itertools

# ==================================================================================
# [KONFIGURASI] - INPUT PARAMETER
# Bagian ini mendefinisikan konstanta yang menjadi acuan ukuran dan warna.
# ==================================================================================
TILE_SIZE = 32
BOARD_X = 0
BOARD_Y = 90
BOARD_W = 1500
BOARD_H = 900

# Titik sampling pixel (offset dari pojok kiri atas setiap kotak)
SCAN_ANGKA_PIXEL_X = 20
SCAN_ANGKA_PIXEL_Y = 25
SCAN_TUTUP_PIXEL_X = 1
SCAN_TUTUP_PIXEL_Y = 1

# Threshold (Ambang Batas) kecocokan gambar
TPL_MATCH_THRESH = 0.95
WINLOSE_THRESH = 0.92

# Peta Warna (Mapping): Mengubah nilai warna BGR menjadi Angka
COLOR_MAP = {
    (255, 0, 0): 1,      # Biru = 1
    (0, 123, 0): 2,      # Hijau = 2
    (0, 0, 255): 3,      # Merah = 3
    (123, 0, 0): 4,      # Biru Tua = 4
    (0, 0, 123): 5,      # Merah Tua = 5
    (123, 123, 0): 6,    # Cyan = 6
    (0, 0, 0): 7,        # Hitam = 7 (atau Bendera/Bom)
    (123, 123, 123): 8   # Abu-abu = 8
}

# ==================================================================================
# [INISIALISASI] - PERSIAPAN SISTEM
# Menyiapkan library screenshot dan memuat aset gambar.
# ==================================================================================
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False
sct = mss.mss()

def load_tpl(path):
    # Memuat template gambar dari folder
    if os.path.exists(path):
        return cv2.imread(path)
    return None

# Memuat aset visual untuk deteksi objek
tpl_tutup = load_tpl("targets/tutup.png")
tpl_kalah = load_tpl("targets/Kalah.png")
tpl_menang = load_tpl("targets/Menang.png")

# ==================================================================================
# [MASUKAN / INPUT] - PENGINDERAAN VISUAL
# Fungsi untuk mengambil data visual dari layar komputer.
# ==================================================================================
def cap(x, y, w, h):
    """
    Mengambil screenshot pada area tertentu (Region of Interest).
    Mengembalikan array numpy (gambar) dalam format BGR.
    """
    mon = {"left": int(x), "top": int(y), "width": int(w), "height": int(h)}
    img = sct.grab(mon)
    return np.array(img, dtype=np.uint8)[:, :, :3]

# ==================================================================================
# [PROSES] - PENGOLAHAN CITRA & MATRIKS
# Mengubah gambar mentah menjadi data terstruktur (Matriks).
# ==================================================================================
def initial_scan_closed_tiles():
    """
    Melakukan pemindaian awal untuk menentukan lokasi presisi papan permainan.
    Menggunakan Template Matching untuk mencari kotak tertutup.
    """
    global Tutupx1, Tutupy1, Tutupx2, Tutupy2, COLS, ROWS, tile_centers
    
    board_screenshot = cap(BOARD_X, BOARD_Y, BOARD_W, BOARD_H)
    
    # Deteksi area board menggunakan template 'tutup.png'
    if tpl_tutup is not None:
        res = cv2.matchTemplate(board_screenshot, tpl_tutup, cv2.TM_CCOEFF_NORMED)
        loc = np.where(res >= TPL_MATCH_THRESH)
        if len(loc[0]) > 0:
            pxs = loc[1] + BOARD_X
            pys = loc[0] + BOARD_Y
            Tutupx1, Tutupy1 = int(pxs.min()), int(pys.min())
            Tutupx2, Tutupy2 = int(pxs.max() + TILE_SIZE), int(pys.max() + TILE_SIZE)
        else:
            Tutupx1, Tutupy1, Tutupx2, Tutupy2 = BOARD_X, BOARD_Y, BOARD_X+BOARD_W, BOARD_Y+BOARD_H
    else:
        Tutupx1, Tutupy1, Tutupx2, Tutupy2 = BOARD_X, BOARD_Y, BOARD_X+BOARD_W, BOARD_Y+BOARD_H

    # Menghitung jumlah kolom dan baris
    COLS = (Tutupx2 - Tutupx1) // TILE_SIZE
    ROWS = (Tutupy2 - Tutupy1) // TILE_SIZE
    
    # Pre-compute: Menghitung titik tengah setiap tile untuk target klik mouse
    tile_centers = [[(Tutupx1 + c * TILE_SIZE + TILE_SIZE // 2,
                      Tutupy1 + r * TILE_SIZE + TILE_SIZE // 2)
                      for c in range(COLS)] for r in range(ROWS)]
    
    print(f"[INFO] Expert Bot Ready: {COLS}x{ROWS} Grid")

def scan_board_to_matrix():
    """
    Mengonversi tangkapan layar menjadi representasi matriks (array 2D).
    Menggunakan teknik Vektorisasi NumPy untuk kecepatan tinggi.
    """
    width = Tutupx2 - Tutupx1
    height = Tutupy2 - Tutupy1
    screenshot = cap(Tutupx1, Tutupy1, width, height)
    
    # Sampling pixel secara massal (Vectorized)
    x_idx_tutup = np.arange(COLS) * TILE_SIZE + SCAN_TUTUP_PIXEL_X
    y_idx_tutup = np.arange(ROWS) * TILE_SIZE + SCAN_TUTUP_PIXEL_Y
    sample_tutup = screenshot[y_idx_tutup[:, None], x_idx_tutup[None, :]]
    
    x_idx_num = np.arange(COLS) * TILE_SIZE + SCAN_ANGKA_PIXEL_X
    y_idx_num = np.arange(ROWS) * TILE_SIZE + SCAN_ANGKA_PIXEL_Y
    sample_num = screenshot[y_idx_num[:, None], x_idx_num[None, :]]
    
    # Masking: Memisahkan tile tertutup (putih) dan terbuka (abu-abu)
    closed_mask = np.all(sample_tutup == [255, 255, 255], axis=2)
    opened_mask = np.all(sample_tutup == [123, 123, 123], axis=2)
    
    matriks = []
    for r in range(ROWS):
        row_chars = []
        for c in range(COLS):
            if closed_mask[r, c]:
                # Cek apakah tile tertutup adalah Bendera (F) atau biasa (-)
                if np.all(sample_num[r, c] == [0, 0, 0]):
                    row_chars.append("F")
                else:
                    row_chars.append("-")
            elif opened_mask[r, c]:
                # Identifikasi angka berdasarkan warna pixel
                color = tuple(sample_num[r, c])
                val = COLOR_MAP.get(color)
                if val:
                    row_chars.append(str(val))
                elif color[0] > 180 and color[1] > 180 and color[2] > 180: # Warna terang = Kosong
                    row_chars.append("0")
                else:
                    row_chars.append("?") # Tidak dikenali
            else:
                 row_chars.append("?")
        matriks.append("".join(row_chars))
    return matriks, tile_centers

# ==================================================================================
# [PROSES] - ALGORITMA PEMECAH MASALAH (SOLVER)
# Otak dari bot yang menentukan langkah berdasarkan logika matematika.
# ==================================================================================

def get_neighbors(c, r, cols, rows):
    """Fungsi bantu: Mengembalikan daftar koordinat 8 tetangga sekitar."""
    n = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0: continue
            nx, ny = c + dx, r + dy
            if 0 <= nx < cols and 0 <= ny < rows:
                n.append((nx, ny))
    return n

def solver_expert_set_logic(matriks):
    """
    Logika Expert: Menggunakan Teori Himpunan (Set Difference).
    Membandingkan area tetangga antar dua angka untuk menemukan kepastian bom/aman.
    """
    
    rows = len(matriks)
    cols = len(matriks[0])
    
    moves_flag = set()
    moves_click = set()
    
    # 1. Pengumpulan Data: Menyimpan info sisa bom dan tetangga tertutup
    # Format: { (x,y): {'val': sisa_bom, 'closed': {set_of_coords}} }
    number_info = {}
    active_numbers = []

    for r in range(rows):
        for c in range(cols):
            ch = matriks[r][c]
            if ch in "12345678":
                val = int(ch)
                neighbors = get_neighbors(c, r, cols, rows)
                
                closed_neighbors = set()
                flagged_neighbors = 0
                
                for (nx, ny) in neighbors:
                    state = matriks[ny][nx]
                    if state == "-":
                        closed_neighbors.add((nx, ny))
                    elif state == "F":
                        flagged_neighbors += 1
                
                remaining_mines = val - flagged_neighbors
                
                # Logika Dasar (Trivial): Jika sisa bom == sisa kotak, flag semua.
                if remaining_mines == 0 and closed_neighbors:
                    moves_click.update(closed_neighbors)
                elif remaining_mines == len(closed_neighbors) and closed_neighbors:
                    moves_flag.update(closed_neighbors)
                
                # Simpan data untuk analisis tingkat lanjut
                if remaining_mines > 0 and closed_neighbors:
                    number_info[(c, r)] = {
                        'val': remaining_mines,
                        'closed': closed_neighbors
                    }
                    active_numbers.append((c, r))

    # Jika logika dasar sudah menemukan langkah, langsung eksekusi (optimasi)
    if moves_flag or moves_click:
        return list(moves_flag), list(moves_click)

    # 2. Logika Himpunan (Advanced): Membandingkan pasangan angka yang berdekatan (sharing neighbors)
    processed_pairs = set()
    
    for i in range(len(active_numbers)):      
        pos1 = active_numbers[i]
        info1 = number_info[pos1]
        set1 = info1['closed']
        val1 = info1['val']
        
        for j in range(i + 1, len(active_numbers)):
            pos2 = active_numbers[j]
            # membandingkan angka yang jaraknya dekat (selisih kordinat <= 2)
            # Optimasi: Lewati jika jarak terlalu jauh (tidak mungkin beririsan)
            if abs(pos1[0]-pos2[0]) + abs(pos1[1]-pos2[1]) > 3:
                continue
                
            info2 = number_info[pos2]
            set2 = info2['closed']
            val2 = info2['val']
            
            # Cek apakah kedua himpunan saling beririsan
            if not set1.intersection(set2):
                continue

            # LOGIKA SUBSET (Jika A ada di dalam B)
            if set1.issubset(set2):
                diff_set = set2 - set1
                diff_val = val2 - val1
                
                if diff_val == 0:
                    # Selisih area pasti AMAN
                    moves_click.update(diff_set)
                elif diff_val == len(diff_set):
                    # Selisih area pasti BOM
                    moves_flag.update(diff_set)

            # LOGIKA SUBSET KEBALIKAN (Jika B ada di dalam A)
            elif set2.issubset(set1):
                diff_set = set1 - set2
                diff_val = val1 - val2
                
                if diff_val == 0:
                    moves_click.update(diff_set)
                elif diff_val == len(diff_set):
                    moves_flag.update(diff_set)

    return list(moves_flag), list(moves_click)

def adven_solver_probability(matriks):
    """
    Logika Probabilitas: Digunakan sebagai jalan terakhir (fallback).
    Menghitung persentase kemungkinan bom di setiap kotak.
    """
    rows = len(matriks)
    cols = len(matriks[0])
    prob_map = {} 
    
    frontier_tiles = set()
    
    for r in range(rows):
        for c in range(cols):
            if matriks[r][c] in "12345678":
                neighbors = get_neighbors(c, r, cols, rows)
                closed = [(nx, ny) for (nx, ny) in neighbors if matriks[ny][nx] == "-"]
                flagged = [1 for (nx, ny) in neighbors if matriks[ny][nx] == "F"]
                
                val = int(matriks[r][c])
                rem = val - sum(flagged)
                
                if not closed: continue
                
                # Hitung probabilitas lokal
                p = rem / len(closed)
                
                for (nx, ny) in closed:
                    frontier_tiles.add((nx, ny))
                    curr = prob_map.get((nx, ny), 0)
                    prob_map[(nx, ny)] = max(curr, p)

    if not prob_map:
        return [], []
        
    # Pilih tile dengan probabilitas bom terendah (paling aman)
    best_tile = min(prob_map, key=prob_map.get)
    best_prob = prob_map[best_tile]
    
    if math.isclose(best_prob, 1.0):
        return [best_tile], []
    
    return [], [best_tile]

# ==================================================================================
# [LUARAN / OUTPUT] - EKSEKUSI FISIK
# Fungsi yang menerjemahkan hasil perhitungan menjadi aksi nyata (Klik Mouse).
# ==================================================================================
def execute_moves(moves_flag, moves_click, coords):
    # Eksekusi Klik Kanan (Pasang Bendera)
    for (x, y) in moves_flag:
        sx, sy = coords[y][x]
        pyautogui.rightClick(sx, sy)
        
    # Eksekusi Klik Kiri (Buka Kotak)
    for (x, y) in moves_click:
        sx, sy = coords[y][x]
        pyautogui.leftClick(sx, sy)

def cek_win_lose_fast():
    """
    Mengecek kondisi akhir permainan (Menang/Kalah) dan melakukan reset.
    """
    pyautogui.press('enter') # Menutup dialog jika ada
    
    # Area spesifik deteksi status game
    x1 = 0
    y1 = 120
    w = 1800
    h = 205 - 120

    screenshot = cap(x1, y1, w, h)

    # Cek kondisi Kalah
    if tpl_kalah is not None:
        res_k = cv2.matchTemplate(screenshot, tpl_kalah, cv2.TM_CCOEFF_NORMED)
        minv, maxv, minloc, maxloc = cv2.minMaxLoc(res_k)
        if maxv >= WINLOSE_THRESH:
            gx = x1 + maxloc[0]
            gy = y1 + maxloc[1]
            pyautogui.click(gx + 20, gy + 20)   # Klik tombol reset
            return "kalah"

    # Cek kondisi Menang
    if tpl_menang is not None:
        res_m = cv2.matchTemplate(screenshot, tpl_menang, cv2.TM_CCOEFF_NORMED)
        minv, maxv, minloc, maxloc = cv2.minMaxLoc(res_m)
        if maxv >= WINLOSE_THRESH:
            gx = x1 + maxloc[0]
            gy = y1 + maxloc[1]
            pyautogui.click(gx + 20, gy + 20)   # Klik tombol reset
            return "menang"

    return None

# ==================================================================================
# [PROGRAM UTAMA] - MAIN LOOP
# Mengatur alur jalannya bot dari awal hingga akhir.
# ==================================================================================
bot_running = False
def toggle_start():
    global bot_running
    bot_running = True
    print("\n[EXPERT] BOT START!\n")
def toggle_stop():
    global bot_running
    bot_running = False
    print("\n[EXPERT] BOT STOP.\n")

keyboard.add_hotkey("F8", toggle_start)
keyboard.add_hotkey("F9", toggle_stop)

def main():
    global bot_running
    last_matriks = None
    first_run = True
    
    game_stats = {'win': 0, 'lose': 0, 'total': 0}
    
    print("=== MINESWEEPER BOT ===")
    print("Tekan F8: Start | F9: Stop")
    
    while True:
        # Menunggu sinyal aktivasi dari pengguna
        if not bot_running:
            time.sleep(0.1)
            continue
            
        if first_run:
            initial_scan_closed_tiles()
            first_run = False
            
        # 1. [MASUKAN -> PROSES] Scan kondisi papan saat ini
        matriks, coords = scan_board_to_matrix()
        
        # 2. [PROSES -> LUARAN] Cek status game (Menang/Kalah)
        status = cek_win_lose_fast()
        if status:
            game_stats['total'] += 1
            game_stats[status == 'menang' and 'win' or 'lose'] += 1
            print(f"Game: {game_stats['total']} | Win: {game_stats['win']} | Lose: {game_stats['lose']}")
            time.sleep(0.5) 
            last_matriks = None
            continue

        # 3. [LUARAN] Auto Start / Restart (Klik tengah jika kosong)
        START_R, START_C = ROWS//2, COLS//2
        if len(matriks) > START_R and len(matriks[0]) > START_C:
            if matriks[START_R][START_C] == "-":
                sx, sy = coords[START_R][START_C]
                pyautogui.leftClick(sx, sy)
                last_matriks = None
                time.sleep(0.1)
                continue

        # 4. [PROSES] Menghitung langkah terbaik (Expert Solver)
        flags, clicks = solver_expert_set_logic(matriks)
        # print(f"[DEBUG] Flags: {flags}")
        flags = list(set(flags))   
        
        # Fallback: Jika logika himpunan buntu, gunakan probabilitas
        if not flags and not clicks:
            # Hanya tebak jika board tidak berubah dari scan terakhir (benar-benar stuck)
            if last_matriks and matriks == last_matriks:
                flags, clicks = adven_solver_probability(matriks)
                
                # Fallback Terakhir: Random click jika benar-benar buntu
                if not flags and not clicks:
                    all_closed = [(c,r) for r in range(len(matriks)) for c in range(len(matriks[0])) if matriks[r][c] == "-"]
                    if all_closed:
                        clicks.append(random.choice(all_closed))
        
        # 5. [LUARAN] Eksekusi langkah yang ditemukan
        if flags or clicks:
            execute_moves(flags, clicks, coords)
            time.sleep(0.02) 
        
        last_matriks = matriks

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass