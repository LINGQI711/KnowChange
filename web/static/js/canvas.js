/**
 * EditorCanvas - 遥感影像编辑画布组件（双层Canvas架构）
 *
 * 架构说明：
 * - 背景层 (bgImg): 显示上传的原始语义图
 * - 编辑层 (editCanvas): 存储用户的画笔、橡皮擦、多边形编辑（永久性编辑）
 * - 覆盖层 (overlayCanvas): 显示矩形框、临时预览等（不影响导出）
 *
 * 导出时只合并：背景图 + 编辑层，完全忽略覆盖层上的矩形框
 *
 * 支持的工具:
 * - brush: 画笔工具（编辑层）
 * - eraser: 橡皮擦工具（编辑层）
 * - poly: 多边形工具（编辑层）
 * - rect: 矩形工具（覆盖层，仅用于指定区域，不影响语义图）
 */

class EditorCanvas {
  constructor(containerId, options = {}) {
    this.container = document.getElementById(containerId);
    if (!this.container) {
      console.error(`Canvas container ${containerId} not found`);
      return;
    }

    this.readOnly = options.readOnly || false;
    this.brushColor = options.brushColor || "#ffffff";
    this.brushSize = options.brushSize || 20;
    this.tool = options.tool || "brush";
    this.placeholderText = options.placeholder || "Waiting for input...";

    // Internal State
    this.isDrawing = false;
    this.startPos = null;
    this.imgSrc = null;
    this.hasUserEdits = false;

    // Polygon State
    this.polyPoints = [];

    // Rectangle Mask State - 支持多个矩形
    this.rectBoundsList = [];
    this.activeRectIndex = -1;

    // Rectangle manipulation state
    this.rectDragMode = null;
    this.rectDragStart = null;
    this.rectOriginalBounds = null;

    this.initDOM();
    this.attachEvents();
  }

  initDOM() {
    this.container.innerHTML = "";
    this.container.className =
      "relative w-full h-full bg-slate-900/50 rounded-lg overflow-hidden border-2 border-slate-700 border-dashed group flex items-center justify-center select-none";

    // Background Image Layer (z-index: 0)
    this.bgImg = document.createElement("img");
    this.bgImg.className =
      "absolute inset-0 w-full h-full object-contain pointer-events-none z-0 hidden";
    this.container.appendChild(this.bgImg);

    // Placeholder Text
    this.placeholder = document.createElement("div");
    this.placeholder.className =
      "absolute inset-0 flex items-center justify-center text-slate-700 text-xs pointer-events-none italic z-0";
    this.placeholder.innerText = this.placeholderText;
    this.container.appendChild(this.placeholder);

    // Edit Canvas Layer - 用于存储用户永久编辑 (z-index: 10)
    this.editCanvas = document.createElement("canvas");
    this.editCanvas.className =
      "absolute inset-0 w-full h-full pointer-events-none z-10 object-contain";
    this.container.appendChild(this.editCanvas);
    this.editCtx = this.editCanvas.getContext("2d", {
      willReadFrequently: true,
    });

    // Overlay Canvas Layer - 用于显示矩形框和交互预览 (z-index: 20)
    this.overlayCanvas = document.createElement("canvas");
    const cursorStyle = this.readOnly ? "cursor-default" : "cursor-crosshair";
    this.overlayCanvas.className = `absolute inset-0 w-full h-full ${cursorStyle} z-20 object-contain touch-none`;
    this.container.appendChild(this.overlayCanvas);
    this.overlayCtx = this.overlayCanvas.getContext("2d", {
      willReadFrequently: true,
    });

    // 为了兼容性，保留 canvas 和 ctx 引用指向 overlayCanvas（用于事件处理）
    this.canvas = this.overlayCanvas;
    this.ctx = this.overlayCtx;

    // Observer for resizing
    this.resizeObserver = new ResizeObserver(() => this.fitToContainer());
    this.resizeObserver.observe(this.container);
  }

  /**
   * 同步所有canvas的尺寸
   */
  syncCanvasSize(width, height) {
    this.editCanvas.width = width;
    this.editCanvas.height = height;
    this.overlayCanvas.width = width;
    this.overlayCanvas.height = height;
  }

  /**
   * 设置背景图片
   * @param {string|null} url - 图片URL或null
   * @param {Object} options - 选项
   * @param {boolean} options.preserveRects - 是否保留矩形框，默认false
   */
  setBackgroundImage(url, options = {}) {
    const { preserveRects = false } = options;

    if (this.imgSrc === url) {
      return;
    }

    this.imgSrc = url;
    this.hasUserEdits = false;

    // 根据选项决定是否清除矩形框
    if (!preserveRects) {
      this.rectBoundsList = [];
      this.activeRectIndex = -1;
      this.rectDragMode = null;
    }

    if (url) {
      this.bgImg.src = url;
      this.bgImg.classList.remove("hidden");
      this.placeholder.classList.add("hidden");

      this.bgImg.onload = () => {
        const naturalWidth = this.bgImg.naturalWidth;
        const naturalHeight = this.bgImg.naturalHeight;
        if (naturalWidth > 0 && naturalHeight > 0) {
          // 同步尺寸
          this.editCanvas.width = naturalWidth;
          this.editCanvas.height = naturalHeight;
          this.overlayCanvas.width = naturalWidth;
          this.overlayCanvas.height = naturalHeight;
          // 清除编辑层内容
          this.editCtx.clearRect(0, 0, naturalWidth, naturalHeight);
          // 重绘覆盖层（包括矩形框，如果保留的话）
          this.redrawOverlay();
        } else {
          this.fitToContainer();
        }
      };

      this.bgImg.onerror = () => {
        console.warn("Failed to load background image");
        this.fitToContainer();
      };
    } else {
      this.bgImg.src = "";
      this.bgImg.classList.add("hidden");
      this.placeholder.classList.remove("hidden");
      this.fitToContainer();
    }
  }

  fitToContainer() {
    if (!this.imgSrc) {
      const containerWidth = this.container.clientWidth;
      const containerHeight = this.container.clientHeight;
      const w = containerWidth > 0 ? containerWidth : 100;
      const h = containerHeight > 0 ? containerHeight : 100;
      this.syncCanvasSize(w, h);
      // 重绘矩形框（如果有的话）
      this.redrawOverlay();
    }
  }

  setTool(tool) {
    if (this.tool === "poly" && tool !== "poly") {
      this.polyPoints = [];
      this.isDrawing = false;
      this.redrawOverlay();
    }
    this.tool = tool;
  }

  setBrushSize(size) {
    this.brushSize = size;
  }

  setBrushColor(color) {
    this.brushColor = color;
  }

  hasEdits() {
    return this.hasUserEdits;
  }

  resetEditState() {
    this.hasUserEdits = false;
  }

  clear() {
    const w = this.editCanvas.width;
    const h = this.editCanvas.height;
    if (w > 0 && h > 0) {
      this.editCtx.clearRect(0, 0, w, h);
      this.overlayCtx.clearRect(0, 0, w, h);
    }
    this.isDrawing = false;
    this.startPos = null;
    this.polyPoints = [];
    this.rectBoundsList = [];
    this.activeRectIndex = -1;
    this.rectDragMode = null;
    this.rectDragStart = null;
    this.rectOriginalBounds = null;
    this.hasUserEdits = false;
  }

  clearRectMask() {
    this.rectBoundsList = [];
    this.activeRectIndex = -1;
    this.rectDragMode = null;
    this.redrawOverlay();
  }

  /**
   * 重绘覆盖层（矩形框等）
   */
  redrawOverlay() {
    if (
      !this.overlayCtx ||
      !this.overlayCanvas.width ||
      !this.overlayCanvas.height
    )
      return;

    // 清除覆盖层
    this.overlayCtx.clearRect(
      0,
      0,
      this.overlayCanvas.width,
      this.overlayCanvas.height,
    );

    // 重绘所有矩形框
    this.drawAllRectMasks();
  }

  /**
   * 检测点是否在某个矩形的控制点或边上
   */
  getRectHitZone(pos) {
    if (this.rectBoundsList.length === 0) return null;

    for (let i = this.rectBoundsList.length - 1; i >= 0; i--) {
      const rect = this.rectBoundsList[i];
      const { x, y, width, height } = rect;
      const handleSize = 10;
      const edgeThreshold = 6;

      // 四个角
      if (
        Math.abs(pos.x - x) < handleSize &&
        Math.abs(pos.y - y) < handleSize
      ) {
        return { index: i, mode: "resize-nw" };
      }
      if (
        Math.abs(pos.x - (x + width)) < handleSize &&
        Math.abs(pos.y - y) < handleSize
      ) {
        return { index: i, mode: "resize-ne" };
      }
      if (
        Math.abs(pos.x - x) < handleSize &&
        Math.abs(pos.y - (y + height)) < handleSize
      ) {
        return { index: i, mode: "resize-sw" };
      }
      if (
        Math.abs(pos.x - (x + width)) < handleSize &&
        Math.abs(pos.y - (y + height)) < handleSize
      ) {
        return { index: i, mode: "resize-se" };
      }

      // 四条边
      if (
        pos.x > x + handleSize &&
        pos.x < x + width - handleSize &&
        Math.abs(pos.y - y) < edgeThreshold
      ) {
        return { index: i, mode: "resize-n" };
      }
      if (
        pos.x > x + handleSize &&
        pos.x < x + width - handleSize &&
        Math.abs(pos.y - (y + height)) < edgeThreshold
      ) {
        return { index: i, mode: "resize-s" };
      }
      if (
        pos.y > y + handleSize &&
        pos.y < y + height - handleSize &&
        Math.abs(pos.x - x) < edgeThreshold
      ) {
        return { index: i, mode: "resize-w" };
      }
      if (
        pos.y > y + handleSize &&
        pos.y < y + height - handleSize &&
        Math.abs(pos.x - (x + width)) < edgeThreshold
      ) {
        return { index: i, mode: "resize-e" };
      }

      // 内部（移动）
      if (pos.x > x && pos.x < x + width && pos.y > y && pos.y < y + height) {
        return { index: i, mode: "move" };
      }
    }

    return null;
  }

  updateCursorForRect(mode) {
    const cursorMap = {
      "resize-nw": "nwse-resize",
      "resize-se": "nwse-resize",
      "resize-ne": "nesw-resize",
      "resize-sw": "nesw-resize",
      "resize-n": "ns-resize",
      "resize-s": "ns-resize",
      "resize-e": "ew-resize",
      "resize-w": "ew-resize",
      move: "move",
    };

    if (mode && cursorMap[mode]) {
      this.overlayCanvas.style.cursor = cursorMap[mode];
    } else {
      this.overlayCanvas.style.cursor = this.readOnly ? "default" : "crosshair";
    }
  }

  /**
   * 获取所有矩形区域的灰度mask数据
   */
  getRectMaskData() {
    if (
      this.rectBoundsList.length === 0 ||
      !this.editCanvas.width ||
      !this.editCanvas.height
    ) {
      return null;
    }

    const maskCanvas = document.createElement("canvas");
    maskCanvas.width = this.editCanvas.width;
    maskCanvas.height = this.editCanvas.height;
    const maskCtx = maskCanvas.getContext("2d");

    maskCtx.fillStyle = "#000000";
    maskCtx.fillRect(0, 0, maskCanvas.width, maskCanvas.height);

    maskCtx.fillStyle = "#FFFFFF";
    for (const rect of this.rectBoundsList) {
      maskCtx.fillRect(rect.x, rect.y, rect.width, rect.height);
    }

    return maskCanvas.toDataURL("image/png");
  }

  /**
   * 获取合并后的画布数据（背景图 + 编辑层，不包括矩形框）
   * 这是传输给后端的语义图数据
   */
  getCanvasData() {
    if (
      !this.editCanvas.width ||
      !this.editCanvas.height ||
      this.editCanvas.width === 0 ||
      this.editCanvas.height === 0
    ) {
      console.warn("Canvas has invalid dimensions");
      return null;
    }

    const tempCanvas = document.createElement("canvas");
    tempCanvas.width = this.editCanvas.width;
    tempCanvas.height = this.editCanvas.height;
    const tCtx = tempCanvas.getContext("2d");

    // 1. 绘制背景图
    if (
      this.imgSrc &&
      this.bgImg.complete &&
      this.bgImg.naturalWidth > 0 &&
      this.bgImg.naturalHeight > 0
    ) {
      tCtx.drawImage(
        this.bgImg,
        0,
        0,
        this.editCanvas.width,
        this.editCanvas.height,
      );
    }

    // 2. 绘制编辑层（用户的画笔、多边形等编辑）
    // 编辑层永远不包含矩形框，所以可以直接绘制
    tCtx.drawImage(this.editCanvas, 0, 0);

    return tempCanvas.toDataURL("image/png");
  }

  // --- 坐标转换 ---

  getPoint(e) {
    const rect = this.overlayCanvas.getBoundingClientRect();
    let clientX, clientY;

    if (e.touches && e.touches.length > 0) {
      clientX = e.touches[0].clientX;
      clientY = e.touches[0].clientY;
    } else {
      clientX = e.clientX;
      clientY = e.clientY;
    }

    const scaleX = this.overlayCanvas.width / rect.width;
    const scaleY = this.overlayCanvas.height / rect.height;

    return {
      x: (clientX - rect.left) * scaleX,
      y: (clientY - rect.top) * scaleY,
    };
  }

  // --- 绘制逻辑 ---

  startDrawing(e) {
    if (this.readOnly) return;

    // 如果是鼠标工具，不执行任何绘制操作
    if (this.tool === "mouse") return;

    const pos = this.getPoint(e);

    if (this.tool === "poly") {
      this.handlePolyClick(pos);
      return;
    }

    if (this.tool === "fill") {
      this.handleFloodFill(pos);
      return;
    }

    if (this.tool === "rect") {
      const hitResult = this.getRectHitZone(pos);
      if (hitResult) {
        // 拖拽/调整已有矩形
        this.activeRectIndex = hitResult.index;
        this.rectDragMode = hitResult.mode;
        this.rectDragStart = pos;
        this.rectOriginalBounds = { ...this.rectBoundsList[hitResult.index] };
        return;
      } else {
        // 绘制新矩形
        this.isDrawing = true;
        this.startPos = pos;
        this.activeRectIndex = -1;
        return;
      }
    }

    // 画笔/橡皮擦工具 - 在编辑层上绘制
    this.isDrawing = true;
    this.startPos = pos;
    this.editCtx.beginPath();
    this.editCtx.moveTo(pos.x, pos.y);
    this.draw(e);
  }

  /**
   * Flood Fill 工具 - 填充连通域
   * 用户点击语义图中的某个颜色区域，将其替换为当前选中的画笔颜色
   */
  handleFloodFill(pos) {
    const x = Math.floor(pos.x);
    const y = Math.floor(pos.y);

    // 获取合并后的图像数据（背景图 + 编辑层）
    const mergedData = this.getMergedImageData();
    if (!mergedData) return;

    const { imageData, width, height } = mergedData;
    const data = imageData.data;

    // 获取目标颜色（点击位置的颜色）
    const targetIdx = (y * width + x) * 4;
    const targetR = data[targetIdx];
    const targetG = data[targetIdx + 1];
    const targetB = data[targetIdx + 2];

    // 解析替换颜色
    const fillColor = this.hexToRgb(this.brushColor);
    if (!fillColor) return;

    // 如果目标颜色和填充颜色相同，不需要操作
    if (
      targetR === fillColor.r &&
      targetG === fillColor.g &&
      targetB === fillColor.b
    ) {
      return;
    }

    // 使用 BFS 进行 flood fill
    const visited = new Set();
    const queue = [[x, y]];
    const pixelsToFill = [];
    const tolerance = 10; // 颜色容差

    const colorMatch = (idx) => {
      const r = data[idx];
      const g = data[idx + 1];
      const b = data[idx + 2];
      return (
        Math.abs(r - targetR) <= tolerance &&
        Math.abs(g - targetG) <= tolerance &&
        Math.abs(b - targetB) <= tolerance
      );
    };

    while (queue.length > 0) {
      const [cx, cy] = queue.shift();
      const key = `${cx},${cy}`;

      if (visited.has(key)) continue;
      if (cx < 0 || cx >= width || cy < 0 || cy >= height) continue;

      const idx = (cy * width + cx) * 4;
      if (!colorMatch(idx)) continue;

      visited.add(key);
      pixelsToFill.push({ x: cx, y: cy });

      // 添加相邻像素（4连通）
      queue.push([cx + 1, cy]);
      queue.push([cx - 1, cy]);
      queue.push([cx, cy + 1]);
      queue.push([cx, cy - 1]);
    }

    // 在编辑层上绘制填充区域
    if (pixelsToFill.length > 0) {
      this.editCtx.fillStyle = this.brushColor;

      // 为了效率，使用 ImageData 直接修改像素
      const editImageData = this.editCtx.getImageData(0, 0, width, height);
      const editData = editImageData.data;

      for (const pixel of pixelsToFill) {
        const idx = (pixel.y * width + pixel.x) * 4;
        editData[idx] = fillColor.r;
        editData[idx + 1] = fillColor.g;
        editData[idx + 2] = fillColor.b;
        editData[idx + 3] = 255;
      }

      this.editCtx.putImageData(editImageData, 0, 0);
      this.hasUserEdits = true;
    }
  }

  /**
   * 获取合并后的图像数据（背景图 + 编辑层）
   */
  getMergedImageData() {
    const width = this.editCanvas.width;
    const height = this.editCanvas.height;

    if (!width || !height) return null;

    const tempCanvas = document.createElement("canvas");
    tempCanvas.width = width;
    tempCanvas.height = height;
    const tCtx = tempCanvas.getContext("2d", { willReadFrequently: true });

    // 绘制背景图
    if (
      this.imgSrc &&
      this.bgImg.complete &&
      this.bgImg.naturalWidth > 0 &&
      this.bgImg.naturalHeight > 0
    ) {
      tCtx.drawImage(this.bgImg, 0, 0, width, height);
    }

    // 绘制编辑层
    tCtx.drawImage(this.editCanvas, 0, 0);

    const imageData = tCtx.getImageData(0, 0, width, height);
    return { imageData, width, height };
  }

  /**
   * 将 Hex 颜色转换为 RGB
   */
  hexToRgb(hex) {
    const result = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex);
    return result
      ? {
          r: parseInt(result[1], 16),
          g: parseInt(result[2], 16),
          b: parseInt(result[3], 16),
        }
      : null;
  }

  handlePolyClick(pos) {
    if (this.polyPoints.length === 0) {
      // 开始新多边形
      this.isDrawing = true;
      this.polyPoints = [pos];

      // 在覆盖层上绘制起始点
      this.redrawOverlay();
      this.overlayCtx.fillStyle = this.brushColor;
      this.overlayCtx.fillRect(pos.x - 2, pos.y - 2, 4, 4);
    } else {
      const start = this.polyPoints[0];
      const dist = Math.sqrt(
        Math.pow(pos.x - start.x, 2) + Math.pow(pos.y - start.y, 2),
      );

      if (dist < 15 && this.polyPoints.length > 2) {
        // 闭合多边形
        this.finishPoly();
      } else {
        // 添加点
        this.polyPoints.push(pos);
      }
    }
  }

  finishPoly() {
    if (this.polyPoints.length < 3) return;

    // 在编辑层上绘制填充的多边形
    this.editCtx.beginPath();
    this.editCtx.moveTo(this.polyPoints[0].x, this.polyPoints[0].y);
    for (let i = 1; i < this.polyPoints.length; i++) {
      this.editCtx.lineTo(this.polyPoints[i].x, this.polyPoints[i].y);
    }
    this.editCtx.closePath();
    this.editCtx.fillStyle = this.brushColor;
    this.editCtx.fill();

    this.hasUserEdits = true;

    // 重置多边形状态
    this.polyPoints = [];
    this.isDrawing = false;

    // 重绘覆盖层（清除多边形预览线）
    this.redrawOverlay();
  }

  draw(e) {
    if (this.readOnly) return;

    const currentPos = this.getPoint(e);

    // 矩形工具
    if (this.tool === "rect") {
      // 拖拽矩形
      if (
        this.rectDragMode &&
        this.rectDragStart &&
        this.rectOriginalBounds &&
        this.activeRectIndex >= 0
      ) {
        const dx = currentPos.x - this.rectDragStart.x;
        const dy = currentPos.y - this.rectDragStart.y;
        const orig = this.rectOriginalBounds;

        let newBounds = { ...orig };

        switch (this.rectDragMode) {
          case "move":
            newBounds.x = orig.x + dx;
            newBounds.y = orig.y + dy;
            break;
          case "resize-nw":
            newBounds.x = orig.x + dx;
            newBounds.y = orig.y + dy;
            newBounds.width = orig.width - dx;
            newBounds.height = orig.height - dy;
            break;
          case "resize-ne":
            newBounds.y = orig.y + dy;
            newBounds.width = orig.width + dx;
            newBounds.height = orig.height - dy;
            break;
          case "resize-sw":
            newBounds.x = orig.x + dx;
            newBounds.width = orig.width - dx;
            newBounds.height = orig.height + dy;
            break;
          case "resize-se":
            newBounds.width = orig.width + dx;
            newBounds.height = orig.height + dy;
            break;
          case "resize-n":
            newBounds.y = orig.y + dy;
            newBounds.height = orig.height - dy;
            break;
          case "resize-s":
            newBounds.height = orig.height + dy;
            break;
          case "resize-w":
            newBounds.x = orig.x + dx;
            newBounds.width = orig.width - dx;
            break;
          case "resize-e":
            newBounds.width = orig.width + dx;
            break;
        }

        // 确保最小尺寸
        if (newBounds.width < 10) newBounds.width = 10;
        if (newBounds.height < 10) newBounds.height = 10;

        // 限制在canvas范围内
        newBounds.x = Math.max(
          0,
          Math.min(newBounds.x, this.overlayCanvas.width - newBounds.width),
        );
        newBounds.y = Math.max(
          0,
          Math.min(newBounds.y, this.overlayCanvas.height - newBounds.height),
        );

        this.rectBoundsList[this.activeRectIndex] = newBounds;
        this.redrawOverlay();
        return;
      }

      // 更新光标
      if (!this.isDrawing) {
        const hitResult = this.getRectHitZone(currentPos);
        this.updateCursorForRect(hitResult ? hitResult.mode : null);
        return;
      }

      // 绘制新矩形预览
      if (this.isDrawing && this.startPos) {
        const x = Math.min(this.startPos.x, currentPos.x);
        const y = Math.min(this.startPos.y, currentPos.y);
        const width = Math.abs(currentPos.x - this.startPos.x);
        const height = Math.abs(currentPos.y - this.startPos.y);

        // 重绘覆盖层
        this.redrawOverlay();

        // 绘制预览矩形
        this.drawSingleRect(this.overlayCtx, { x, y, width, height });
      }
      return;
    }

    // 多边形工具 - 在覆盖层上绘制预览
    if (this.tool === "poly") {
      if (this.polyPoints.length > 0) {
        // 重绘覆盖层
        this.redrawOverlay();

        // 绘制多边形预览线
        this.overlayCtx.beginPath();
        this.overlayCtx.strokeStyle = this.brushColor;
        this.overlayCtx.lineWidth = 2;
        this.overlayCtx.moveTo(this.polyPoints[0].x, this.polyPoints[0].y);
        for (let i = 1; i < this.polyPoints.length; i++) {
          this.overlayCtx.lineTo(this.polyPoints[i].x, this.polyPoints[i].y);
        }
        this.overlayCtx.lineTo(currentPos.x, currentPos.y);
        this.overlayCtx.stroke();

        // 绘制顶点
        this.overlayCtx.fillStyle = "#fff";
        for (const p of this.polyPoints) {
          this.overlayCtx.fillRect(p.x - 2, p.y - 2, 4, 4);
        }

        // 绘制起始点指示器
        this.overlayCtx.fillStyle = "#00ff00";
        this.overlayCtx.fillRect(
          this.polyPoints[0].x - 3,
          this.polyPoints[0].y - 3,
          6,
          6,
        );

        // 闭合提示
        const start = this.polyPoints[0];
        const dist = Math.sqrt(
          Math.pow(currentPos.x - start.x, 2) +
            Math.pow(currentPos.y - start.y, 2),
        );
        if (dist < 15 && this.polyPoints.length > 2) {
          this.overlayCtx.beginPath();
          this.overlayCtx.arc(start.x, start.y, 8, 0, Math.PI * 2);
          this.overlayCtx.strokeStyle = "#00ff00";
          this.overlayCtx.stroke();
        }
      }
      return;
    }

    // Fill 工具不需要拖拽绘制
    if (this.tool === "fill") {
      return;
    }

    // 画笔/橡皮擦工具 - 在编辑层上绘制
    if (!this.isDrawing) return;

    this.editCtx.lineWidth = this.brushSize;
    this.editCtx.lineCap = "round";
    this.editCtx.lineJoin = "round";

    if (this.tool === "eraser") {
      this.editCtx.globalCompositeOperation = "destination-out";
    } else {
      this.editCtx.globalCompositeOperation = "source-over";
      this.editCtx.strokeStyle = this.brushColor;
    }

    this.editCtx.lineTo(currentPos.x, currentPos.y);
    this.editCtx.stroke();
  }

  stopDrawing(e) {
    if (this.tool === "poly") return;

    // 矩形工具
    if (this.tool === "rect") {
      if (this.rectDragMode) {
        // 拖拽结束
        this.rectDragMode = null;
        this.rectDragStart = null;
        this.rectOriginalBounds = null;
        this.activeRectIndex = -1;
        return;
      }

      // 新矩形绘制结束
      if (this.isDrawing && this.startPos && e) {
        const currentPos = this.getPoint(e);
        const x = Math.min(this.startPos.x, currentPos.x);
        const y = Math.min(this.startPos.y, currentPos.y);
        const width = Math.abs(currentPos.x - this.startPos.x);
        const height = Math.abs(currentPos.y - this.startPos.y);

        if (width > 5 && height > 5) {
          this.rectBoundsList.push({ x, y, width, height });
          this.redrawOverlay();
        }

        this.isDrawing = false;
        this.startPos = null;
      }
      return;
    }

    // 画笔/橡皮擦工具
    if (!this.isDrawing) return;

    this.hasUserEdits = true;
    this.editCtx.globalCompositeOperation = "source-over";

    this.isDrawing = false;
    this.startPos = null;
    this.editCtx.beginPath();
  }

  /**
   * 绘制单个矩形框
   */
  drawSingleRect(ctx, rect) {
    const { x, y, width, height } = rect;

    // 虚线矩形框
    ctx.beginPath();
    ctx.setLineDash([8, 4]);
    ctx.strokeStyle = "#FFFFFF";
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, width, height);
    ctx.setLineDash([]);

    // 角点标记
    const cornerSize = 8;
    ctx.fillStyle = "#FFFFFF";
    ctx.fillRect(
      x - cornerSize / 2,
      y - cornerSize / 2,
      cornerSize,
      cornerSize,
    );
    ctx.fillRect(
      x + width - cornerSize / 2,
      y - cornerSize / 2,
      cornerSize,
      cornerSize,
    );
    ctx.fillRect(
      x - cornerSize / 2,
      y + height - cornerSize / 2,
      cornerSize,
      cornerSize,
    );
    ctx.fillRect(
      x + width - cornerSize / 2,
      y + height - cornerSize / 2,
      cornerSize,
      cornerSize,
    );

    // 边中点标记
    const midSize = 6;
    ctx.fillRect(
      x + width / 2 - midSize / 2,
      y - midSize / 2,
      midSize,
      midSize,
    );
    ctx.fillRect(
      x + width / 2 - midSize / 2,
      y + height - midSize / 2,
      midSize,
      midSize,
    );
    ctx.fillRect(
      x - midSize / 2,
      y + height / 2 - midSize / 2,
      midSize,
      midSize,
    );
    ctx.fillRect(
      x + width - midSize / 2,
      y + height / 2 - midSize / 2,
      midSize,
      midSize,
    );
  }

  /**
   * 绘制所有矩形框
   */
  drawAllRectMasks() {
    for (const rect of this.rectBoundsList) {
      this.drawSingleRect(this.overlayCtx, rect);
    }
  }

  // 兼容性方法：保留旧的方法名
  drawPermanentRectMask() {
    this.redrawOverlay();
  }

  attachEvents() {
    const c = this.overlayCanvas;
    c.addEventListener("mousedown", this.startDrawing.bind(this));
    c.addEventListener("mousemove", this.draw.bind(this));
    c.addEventListener("mouseup", this.stopDrawing.bind(this));
    c.addEventListener("mouseleave", this.stopDrawing.bind(this));

    c.addEventListener("touchstart", this.startDrawing.bind(this));
    c.addEventListener("touchmove", this.draw.bind(this));
    c.addEventListener("touchend", this.stopDrawing.bind(this));
  }
}
