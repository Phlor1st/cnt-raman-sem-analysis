// ===== Ручной эталон диаметров УНТ (СЭМ SM-50, ИНХ СО РАН, 1536x1024, x50 000) =====
// Порядок: 1) открыть TIFF (13135 или 13140); 2) Plugins > Macros > Run... > этот файл.
// Макрос:
//  - задаёт масштаб из метаданных: ширина кадра 2560 нм = 1536 пикс (1.667 нм/пикс);
//  - рисует 40 пронумерованных точек (сетка 8 x 5) только в области снимка (без нижней панели);
//  - настраивает измерения: длина отрезка (нм) + центр отрезка X, Y (нм) + угол;
//  - открывает ROI Manager (туда добавляются отрезки клавишей T);
//  - включает инструмент «прямая линия».
if (nImages == 0) exit("Сначала открой TIFF-снимок (File > Open).");
if (getWidth() != 1536) showMessage("Внимание", "Ширина снимка " + getWidth() + " пикс, а не 1536.\nМасштаб в макросе рассчитан на снимки x50 000 SM-50 — проверь файл.");
run("Set Scale...", "distance=1536 known=2560 unit=nm");
run("Set Measurements...", "centroid display redirect=None decimal=2");
Overlay.remove;
nx = 8; ny = 5; W = 1536; H = 1024;          // H = 1024: без информационной панели внизу
setFont("SansSerif", 20, "bold");
setColor("yellow");
for (j = 0; j < ny; j++) {
  for (i = 0; i < nx; i++) {
    x = (i + 0.5) * W / nx; y = (j + 0.5) * H / ny; k = j * nx + i + 1;
    makeOval(x - 6, y - 6, 12, 12);
    Overlay.addSelection("yellow", 2);
    Overlay.drawString("" + k, x + 8, y - 8);
  }
}
Overlay.show;
run("Select None");
run("ROI Manager...");
roiManager("reset");
setTool("line");
print("\\Clear");
print("Готово. Масштаб: 1536 пикс = 2560 нм (" + d2s(2560/1536, 3) + " нм/пикс).");
print("Для каждой точки 1..40: отрезок поперёк ближайшей трубки -> M (замер) -> T (в ROI Manager).");
print("В конце: Results > File > Save As... (CSV) и ROI Manager > More > Save... (zip).");
