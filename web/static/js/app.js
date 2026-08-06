/**
 * CAPTAIN - 遥感影像智能成图与编辑平台
 *
 * 主应用逻辑文件，与 diffusion-studio-pro 的 TypeScript 版本保持一致
 */

document.addEventListener("DOMContentLoaded", () => {
  // --- State Management ---
  const state = {
    mode: "RS_INPAINT", // RS_INPAINT, RS_SEMANTIC_LAYOUT
    generateMode: "all", // all, semantic, image
    baseImage: null,
    baseImageFileName: null, // 存储文件名
    uploadedSemantic: null,
    semanticFileName: null, // 存储文件名
    originalSemantic: null, // 存储原始语义图（未编辑的）
    isGenerating: false,
    generatingMode: null, // 记录哪个模式正在生成
    history: [],
    colorLabels: {}, // Format: { "#HEXCOLOR": "Label" }
    selectedBrushColor: "#FFFFFF",
    currentResult: null,
    editorTool: "mouse", // mouse, brush, poly, rect, eraser, fill
    brushToolSize: 20,
    eraserToolSize: 40,
    hasLoadedJson: false, // 追踪是否加载了JSON文件
    regionPrompt: "", // 存储矩形区域的prompt
    rectMaskData: null, // 存储矩形mask数据
    isModelReady: false, // 追踪模型是否已加载
    isFirstGeneration: true, // 追踪是否是首次生成
    iterationCounter: 0, // 迭代计数器，用于文件名后缀_n
    originalBaseFileName: null, // 记录原始输入的基础文件名
    originalSemanticFileBaseName: null, // 记录原始输入的语义图基础文件名
  };

  // --- 各模式的状态缓存 ---
  const modeStateCache = {
    RS_INPAINT: null,
    RS_SEMANTIC_LAYOUT: null,
  };

  // --- DOM Elements ---
  const els = {
    modeBtns: document.querySelectorAll("[data-mode]"),
    fileInputSemantic: document.getElementById("file-semantic"),
    fileInputBase: document.getElementById("file-base"),
    fileInputJson: document.getElementById("file-json"),
    imgPreviewSemantic: document.getElementById("img-preview-semantic"),
    imgPreviewBase: document.getElementById("img-preview-base"),
    uploadPlaceholderSemantic: document.getElementById(
      "upload-placeholder-semantic",
    ),
    uploadPlaceholderBase: document.getElementById("upload-placeholder-base"),
    sectionBaseImage: document.getElementById("section-base-image"),
    baseImageOptional: document.getElementById("base-image-optional"),
    legendContainer: document.getElementById("legend-container"),
    legendEmpty: document.getElementById("legend-empty"),
    btnDownloadTemplate: document.getElementById("btn-download-template"),
    btnGenerate: document.getElementById("btn-generate"),
    generateIcon: document.getElementById("generate-icon"),
    generateText: document.getElementById("generate-text"),
    modeDisplay: document.getElementById("mode-display"),
    historyContainer: document.getElementById("history-container"),
    historyEmpty: document.getElementById("history-empty"),

    // Workspace Panels
    containerPreview: document.getElementById("container-preview"),
    row1: document.getElementById("grid-row-1"),
    row2: document.getElementById("grid-row-2"),
    boxSourceImageWrapper: document.getElementById("box-source-image-wrapper"),
    boxInputSemantic: document.getElementById("box-input-semantic"),
    boxInputSemanticWrapper: document.getElementById(
      "box-input-semantic-wrapper",
    ),
    inputSemanticLabel: document.getElementById("input-semantic-label"),
    boxResult: document.getElementById("box-result"),
    boxResultWrapper: document.getElementById("box-result-wrapper"),
    boxSemanticCheck: document.getElementById("box-semantic-check"),
    boxSemanticCheckWrapper: document.getElementById(
      "box-semantic-check-wrapper",
    ),

    // Outputs
    outputResult: document.getElementById("output-result"),
    outputResultImg: document.getElementById("output-result-img"),
    outputResultPlaceholder: document.getElementById(
      "output-result-placeholder",
    ),
    outputResultLoading: document.getElementById("output-result-loading"),
    outputSemantic: document.getElementById("output-semantic"),
    outputSemanticImg: document.getElementById("output-semantic-img"),
    outputSemanticPlaceholder: document.getElementById(
      "output-semantic-placeholder",
    ),
    outputSemanticLoading: document.getElementById("output-semantic-loading"),

    // Toolbar
    toolbar: document.getElementById("toolbar"),
    btnToolMouse: document.getElementById("btn-tool-mouse"),
    btnToolBrush: document.getElementById("btn-tool-brush"),
    btnToolPoly: document.getElementById("btn-tool-poly"),
    btnToolRect: document.getElementById("btn-tool-rect"),
    btnToolEraser: document.getElementById("btn-tool-eraser"),
    btnToolFill: document.getElementById("btn-tool-fill"),
    btnClearRect: document.getElementById("btn-tool-clear-rect"),
    btnClear: document.getElementById("btn-tool-clear"),
    sliderContainer: document.getElementById("slider-container"),
    sliderLabel: document.getElementById("slider-label"),
    sliderInput: document.getElementById("slider-input"),
    sliderValue: document.getElementById("slider-value"),

    // Download Buttons
    btnDownloadResult: document.getElementById("btn-download-result"),
    btnDownloadSemantic: document.getElementById("btn-download-semantic"),

    // Use as Input Buttons
    btnUseResultAsInput: document.getElementById("btn-use-result-as-input"),
    btnUseSemanticAsInput: document.getElementById("btn-use-semantic-as-input"),

    // Add Category Button
    btnAddCategory: document.getElementById("btn-add-category"),

    // File path display elements
    filePathSemantic: document.getElementById("file-path-semantic"),
    fileNameSemantic: document.getElementById("file-name-semantic"),
    filePathBase: document.getElementById("file-path-base"),
    fileNameBase: document.getElementById("file-name-base"),

    // Remove buttons for images
    btnRemoveBase: document.getElementById("btn-remove-base"),
    btnRemoveSemantic: document.getElementById("btn-remove-semantic"),

    // Prompt Section
    promptSection: document.getElementById("prompt-section"),
    regionPromptInput: document.getElementById("region-prompt-input"),

    // Generate Mode Section
    generateModeSection: document.getElementById("generate-mode-section"),
    btnGenAll: document.getElementById("btn-gen-all"),
    btnGenSemantic: document.getElementById("btn-gen-semantic"),
    btnGenImage: document.getElementById("btn-gen-image"),

    // Modal Elements
    modalOverlay: document.getElementById("modal-overlay"),
    modalBackdrop: document.getElementById("modal-backdrop"),
    modalContent: document.getElementById("modal-content"),
    modalIcon: document.getElementById("modal-icon"),
    modalTitle: document.getElementById("modal-title"),
    modalMessage: document.getElementById("modal-message"),
    modalCloseX: document.getElementById("modal-close-x"),
    modalInputContainer: document.getElementById("modal-input-container"),
    modalInput: document.getElementById("modal-input"),
    modalBtnCancel: document.getElementById("modal-btn-cancel"),
    modalBtnConfirm: document.getElementById("modal-btn-confirm"),
    toastContainer: document.getElementById("toast-container"),
    modelLoadingBanner: document.getElementById("model-loading-banner"),
  };

  // --- Model Loading Banner Functions ---
  const ModelLoadingBanner = {
    _autoHideTimer: null,
    show(autoHideDelay = 8000) {
      if (els.modelLoadingBanner) {
        els.modelLoadingBanner.classList.remove("-translate-y-full");
        els.modelLoadingBanner.classList.add("translate-y-0");

        // 清除之前的计时器
        if (this._autoHideTimer) {
          clearTimeout(this._autoHideTimer);
        }

        // 设置自动消失计时器（默认8秒后自动消失）
        if (autoHideDelay > 0) {
          this._autoHideTimer = setTimeout(() => {
            this.hide(0);
          }, autoHideDelay);
        }
      }
    },
    hide(delay = 0) {
      // 清除自动消失计时器
      if (this._autoHideTimer) {
        clearTimeout(this._autoHideTimer);
        this._autoHideTimer = null;
      }

      setTimeout(() => {
        if (els.modelLoadingBanner) {
          els.modelLoadingBanner.classList.remove("translate-y-0");
          els.modelLoadingBanner.classList.add("-translate-y-full");
        }
      }, delay);
    },
  };

  // --- Check Model Status ---
  async function checkModelStatus() {
    try {
      const response = await fetch("/api/model/status");
      const data = await response.json();
      if (data.success) {
        state.isModelReady = data.model_ready;
        if (data.model_ready) {
          state.isFirstGeneration = false;
        }
      }
    } catch (err) {
      console.warn("无法检查模型状态:", err);
    }
  }

  // 页面加载时检查模型状态
  checkModelStatus();

  // --- Modern Modal System ---
  const Modal = {
    _resolve: null,
    _type: null,

    // Modal 图标配置
    icons: {
      info: {
        bg: "bg-primary-500/20",
        icon: "fas fa-info-circle",
        color: "text-primary-400",
      },
      success: {
        bg: "bg-emerald-500/20",
        icon: "fas fa-check-circle",
        color: "text-emerald-400",
      },
      warning: {
        bg: "bg-amber-500/20",
        icon: "fas fa-exclamation-triangle",
        color: "text-amber-400",
      },
      error: {
        bg: "bg-rose-500/20",
        icon: "fas fa-times-circle",
        color: "text-rose-400",
      },
      confirm: {
        bg: "bg-blue-500/20",
        icon: "fas fa-question-circle",
        color: "text-blue-400",
      },
      prompt: {
        bg: "bg-violet-500/20",
        icon: "fas fa-edit",
        color: "text-violet-400",
      },
    },

    // 显示弹窗
    show(options) {
      const {
        type = "info",
        title = "",
        message = "",
        confirmText = "确定",
        cancelText = "取消",
        showCancel = false,
        showCloseX = true,
        inputPlaceholder = "",
        inputValue = "",
      } = options;

      this._type = type;
      const iconConfig = this.icons[type] || this.icons.info;

      // 设置图标
      els.modalIcon.className = `shrink-0 w-12 h-12 rounded-xl flex items-center justify-center ${iconConfig.bg}`;
      els.modalIcon.innerHTML = `<i class="${iconConfig.icon} text-xl ${iconConfig.color}"></i>`;

      // 设置标题和消息
      els.modalTitle.textContent = title;
      els.modalMessage.innerHTML = message;

      // 设置按钮文本
      els.modalBtnConfirm.textContent = confirmText;
      els.modalBtnCancel.textContent = cancelText;

      // 显示/隐藏取消按钮
      if (showCancel) {
        els.modalBtnCancel.classList.remove("hidden");
      } else {
        els.modalBtnCancel.classList.add("hidden");
      }

      // 显示/隐藏关闭按钮
      if (showCloseX && !showCancel) {
        els.modalCloseX.classList.remove("hidden");
      } else {
        els.modalCloseX.classList.add("hidden");
      }

      // 处理输入框
      if (type === "prompt") {
        els.modalInputContainer.classList.remove("hidden");
        els.modalInput.placeholder = inputPlaceholder;
        els.modalInput.value = inputValue;
        setTimeout(() => els.modalInput.focus(), 100);
      } else {
        els.modalInputContainer.classList.add("hidden");
      }

      // 根据类型设置确认按钮样式
      if (type === "error" || type === "warning") {
        els.modalBtnConfirm.className =
          "px-5 py-2.5 rounded-xl text-sm font-medium bg-gradient-to-r from-rose-500 to-rose-600 text-white hover:from-rose-400 hover:to-rose-500 shadow-lg shadow-rose-500/25 transition-all";
      } else {
        els.modalBtnConfirm.className =
          "px-5 py-2.5 rounded-xl text-sm font-medium bg-gradient-to-r from-primary-500 to-primary-600 text-white hover:from-primary-400 hover:to-primary-500 shadow-lg shadow-primary-500/25 transition-all";
      }

      // 显示弹窗
      els.modalOverlay.classList.remove("hidden");
      requestAnimationFrame(() => {
        els.modalBackdrop.classList.remove("opacity-0");
        els.modalContent.classList.remove("scale-95", "opacity-0");
        els.modalContent.classList.add("scale-100", "opacity-100");
      });

      return new Promise((resolve) => {
        this._resolve = resolve;
      });
    },

    // 隐藏弹窗
    hide(result = null) {
      els.modalBackdrop.classList.add("opacity-0");
      els.modalContent.classList.remove("scale-100", "opacity-100");
      els.modalContent.classList.add("scale-95", "opacity-0");

      setTimeout(() => {
        els.modalOverlay.classList.add("hidden");
        if (this._resolve) {
          this._resolve(result);
          this._resolve = null;
        }
      }, 200);
    },

    // 便捷方法：提示框
    alert(message, title = "提示", type = "info") {
      return this.show({
        type,
        title,
        message,
        showCancel: false,
        showCloseX: true,
      });
    },

    // 便捷方法：成功提示
    success(message, title = "成功") {
      return this.show({
        type: "success",
        title,
        message,
        showCancel: false,
      });
    },

    // 便捷方法：错误提示
    error(message, title = "错误") {
      return this.show({
        type: "error",
        title,
        message,
        showCancel: false,
      });
    },

    // 便捷方法：警告提示
    warning(message, title = "警告") {
      return this.show({
        type: "warning",
        title,
        message,
        showCancel: false,
      });
    },

    // 便捷方法：确认框
    confirm(message, title = "确认") {
      return this.show({
        type: "confirm",
        title,
        message,
        showCancel: true,
        showCloseX: false,
        confirmText: "确定",
        cancelText: "取消",
      });
    },

    // 便捷方法：输入框
    prompt(message, defaultValue = "", title = "输入", placeholder = "") {
      return this.show({
        type: "prompt",
        title,
        message,
        showCancel: true,
        showCloseX: false,
        confirmText: "确定",
        cancelText: "取消",
        inputPlaceholder: placeholder,
        inputValue: defaultValue,
      });
    },

    // 初始化事件监听
    init() {
      // 确认按钮
      els.modalBtnConfirm.addEventListener("click", () => {
        if (this._type === "prompt") {
          const value = els.modalInput.value.trim();
          this.hide(value || null);
        } else {
          this.hide(true);
        }
      });

      // 取消按钮
      els.modalBtnCancel.addEventListener("click", () => {
        this.hide(null);
      });

      // 关闭按钮
      els.modalCloseX.addEventListener("click", () => {
        this.hide(null);
      });

      // 点击背景关闭（仅 alert 类型）
      els.modalBackdrop.addEventListener("click", () => {
        if (this._type !== "confirm" && this._type !== "prompt") {
          this.hide(null);
        }
      });

      // ESC 键关闭
      document.addEventListener("keydown", (e) => {
        if (
          e.key === "Escape" &&
          !els.modalOverlay.classList.contains("hidden")
        ) {
          if (this._type === "confirm" || this._type === "prompt") {
            this.hide(null);
          } else {
            this.hide(null);
          }
        }
        // Enter 键确认（仅 prompt 类型）
        if (
          e.key === "Enter" &&
          this._type === "prompt" &&
          !els.modalOverlay.classList.contains("hidden")
        ) {
          const value = els.modalInput.value.trim();
          this.hide(value || null);
        }
      });
    },
  };

  // --- Toast Notification System ---
  const Toast = {
    show(message, type = "info", duration = 3000) {
      const iconMap = {
        info: "fas fa-info-circle text-primary-400",
        success: "fas fa-check-circle text-emerald-400",
        warning: "fas fa-exclamation-triangle text-amber-400",
        error: "fas fa-times-circle text-rose-400",
      };

      const bgMap = {
        info: "border-primary-500/30",
        success: "border-emerald-500/30",
        warning: "border-amber-500/30",
        error: "border-rose-500/30",
      };

      const toast = document.createElement("div");
      toast.className = `pointer-events-auto flex items-center gap-3 px-4 py-3 bg-dark-200/95 backdrop-blur-lg border ${bgMap[type]} rounded-xl shadow-xl transform translate-x-full transition-transform duration-300`;
      toast.innerHTML = `
        <i class="${iconMap[type]}"></i>
        <span class="text-sm text-slate-200">${message}</span>
      `;

      els.toastContainer.appendChild(toast);

      // 触发动画
      requestAnimationFrame(() => {
        toast.classList.remove("translate-x-full");
        toast.classList.add("translate-x-0");
      });

      // 自动移除
      setTimeout(() => {
        toast.classList.remove("translate-x-0");
        toast.classList.add("translate-x-full");
        setTimeout(() => toast.remove(), 300);
      }, duration);
    },

    info(message, duration) {
      this.show(message, "info", duration);
    },
    success(message, duration) {
      this.show(message, "success", duration);
    },
    warning(message, duration) {
      this.show(message, "warning", duration);
    },
    error(message, duration) {
      this.show(message, "error", duration);
    },
  };

  // 初始化 Modal 系统
  Modal.init();

  // --- Initialize Canvases ---
  // Read-only canvas for displaying base/source image
  const baseCanvas = new EditorCanvas("canvas-wrapper-base", {
    readOnly: true,
    placeholder: "Source Image",
  });

  // Editable canvas for semantic map
  const semanticCanvas = new EditorCanvas("canvas-wrapper-input", {
    readOnly: true, // Will be set based on mode
    placeholder: "Semantic Map Input",
    brushColor: state.selectedBrushColor,
    brushSize: state.brushToolSize,
  });

  // --- Helper Functions ---

  function getActiveSize() {
    return state.editorTool === "eraser"
      ? state.eraserToolSize
      : state.brushToolSize;
  }

  function setActiveSize(size) {
    if (state.editorTool === "eraser") {
      state.eraserToolSize = parseInt(size);
    } else {
      state.brushToolSize = parseInt(size);
    }
    semanticCanvas.setBrushSize(parseInt(size));
    renderToolbar();
  }

  function resetAll() {
    state.baseImage = null;
    state.baseImageFileName = null;
    state.uploadedSemantic = null;
    state.semanticFileName = null;
    state.originalSemantic = null; // 重置原始语义图
    state.colorLabels = {};
    state.currentResult = null;
    state.editorTool = "mouse"; // 重置为鼠标工具
    state.brushToolSize = 20;
    state.eraserToolSize = 40;
    state.hasLoadedJson = false; // 重置JSON加载状态
    state.regionPrompt = "";
    state.rectMaskData = null;
    state.generateMode = "all"; // 重置生成模式
    state.iterationCounter = 0; // 重置迭代计数器
    state.originalBaseFileName = null;
    state.originalSemanticFileBaseName = null;

    // Clear Canvases
    baseCanvas.setBackgroundImage(null);
    semanticCanvas.setBackgroundImage(null);
    semanticCanvas.clear();
    semanticCanvas.clearRectMask(); // 清除矩形mask

    // Reset Inputs
    if (els.fileInputSemantic) els.fileInputSemantic.value = "";
    if (els.fileInputBase) els.fileInputBase.value = "";
    if (els.fileInputJson) els.fileInputJson.value = "";
    if (els.regionPromptInput) els.regionPromptInput.value = "";

    renderUI();
  }

  // 删除原图
  function removeBaseImage() {
    state.baseImage = null;
    state.baseImageFileName = null;
    state.originalBaseFileName = null;
    state.iterationCounter = 0; // 重置迭代计数器
    state.currentResult = null; // 清除当前结果
    baseCanvas.setBackgroundImage(null);
    if (els.fileInputBase) els.fileInputBase.value = "";
    renderUI();
    Toast.info("已移除原图");
  }

  // 删除语义图
  function removeSemanticImage() {
    state.uploadedSemantic = null;
    state.semanticFileName = null;
    state.originalSemantic = null;
    state.originalSemanticFileBaseName = null;
    state.iterationCounter = 0; // 重置迭代计数器
    state.currentResult = null; // 清除当前结果
    semanticCanvas.setBackgroundImage(null);
    semanticCanvas.clear();
    semanticCanvas.clearRectMask(); // 删除语义图时清除矩形框
    if (els.fileInputSemantic) els.fileInputSemantic.value = "";
    renderUI();
    Toast.info("已移除语义图");
  }

  // 保存当前模式的状态到缓存
  function saveModeState(mode) {
    modeStateCache[mode] = {
      baseImage: state.baseImage,
      baseImageFileName: state.baseImageFileName,
      uploadedSemantic: state.uploadedSemantic,
      semanticFileName: state.semanticFileName,
      originalSemantic: state.originalSemantic,
      colorLabels: { ...state.colorLabels },
      currentResult: state.currentResult,
      generateMode: state.generateMode,
      hasLoadedJson: state.hasLoadedJson,
      regionPrompt: state.regionPrompt,
      editorTool: state.editorTool,
      brushToolSize: state.brushToolSize,
      eraserToolSize: state.eraserToolSize,
      selectedBrushColor: state.selectedBrushColor,
    };
  }

  // 从缓存恢复模式状态
  function restoreModeState(mode) {
    const cached = modeStateCache[mode];
    if (cached) {
      state.baseImage = cached.baseImage;
      state.baseImageFileName = cached.baseImageFileName;
      state.uploadedSemantic = cached.uploadedSemantic;
      state.semanticFileName = cached.semanticFileName;
      state.originalSemantic = cached.originalSemantic;
      state.colorLabels = { ...cached.colorLabels };
      state.currentResult = cached.currentResult;
      state.generateMode = cached.generateMode;
      state.hasLoadedJson = cached.hasLoadedJson;
      state.regionPrompt = cached.regionPrompt;
      state.editorTool = cached.editorTool;
      state.brushToolSize = cached.brushToolSize;
      state.eraserToolSize = cached.eraserToolSize;
      state.selectedBrushColor = cached.selectedBrushColor;

      // 切换模式时清除矩形框（在设置背景图之前清除，确保切换模式时矩形框被清除）
      // 矩形框只在RS_SEMANTIC_LAYOUT模式下使用，切换到AI Gen时需要清除
      semanticCanvas.clearRectMask();

      // 恢复canvas状态
      baseCanvas.setBackgroundImage(state.baseImage);
      // 设置语义图背景，不保留矩形框（因为已经在上面清除了）
      semanticCanvas.setBackgroundImage(state.uploadedSemantic, {
        preserveRects: false,
      });
      semanticCanvas.setBrushColor(state.selectedBrushColor);
      semanticCanvas.setBrushSize(state.brushToolSize);

      // 恢复prompt输入
      if (els.regionPromptInput) {
        els.regionPromptInput.value = state.regionPrompt;
      }

      return true;
    }
    return false;
  }

  // 切换模式
  function switchMode(newMode) {
    if (newMode === state.mode) return;

    // 保存当前模式状态
    saveModeState(state.mode);

    // 切换模式
    const oldMode = state.mode;
    state.mode = newMode;

    // 尝试恢复新模式的缓存状态
    if (!restoreModeState(newMode)) {
      // 如果没有缓存，重置为初始状态（但不改变isGenerating）
      state.baseImage = null;
      state.baseImageFileName = null;
      state.uploadedSemantic = null;
      state.semanticFileName = null;
      state.originalSemantic = null;
      state.colorLabels = {};
      state.currentResult = null;
      state.editorTool = "mouse"; // 重置为鼠标工具
      state.brushToolSize = 20;
      state.eraserToolSize = 40;
      state.hasLoadedJson = false;
      state.regionPrompt = "";
      state.rectMaskData = null;
      state.generateMode = "all";

      // Clear Canvases
      baseCanvas.setBackgroundImage(null);
      semanticCanvas.setBackgroundImage(null);
      semanticCanvas.clear();
      semanticCanvas.clearRectMask();

      // Reset Inputs
      if (els.fileInputSemantic) els.fileInputSemantic.value = "";
      if (els.fileInputBase) els.fileInputBase.value = "";
      if (els.fileInputJson) els.fileInputJson.value = "";
      if (els.regionPromptInput) els.regionPromptInput.value = "";
    }

    // 切换模式时，更新加载状态显示
    // 如果有其他模式正在生成，当前模式应该显示placeholder而不是loading
    renderLoadingState(state.isGenerating);
    renderUI();
  }

  function clearCanvasEdits() {
    semanticCanvas.clear();
  }

  function clearRectMask() {
    semanticCanvas.clearRectMask();
    Toast.info("已清除所有矩形框", 2000);
  }

  // --- JSON Legend Handling ---

  function handleJsonUpload(file) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      try {
        const json = JSON.parse(ev.target.result);
        if (typeof json === "object" && json !== null) {
          const newLabels = {};

          // 支持两种格式：
          // 格式1 (新): { "#HEXCOLOR": "Label" } e.g. { "#FF9966": "Grassland" }
          // 格式2 (旧): { "Label": "#HEXCOLOR" } e.g. { "草地": "#FF9966" }
          Object.entries(json).forEach(([key, value]) => {
            if (key.startsWith("#")) {
              // 新格式: key 是颜色，value 是标签
              const hexColor = key.trim().toUpperCase();
              newLabels[hexColor] = value;
            } else if (typeof value === "string" && value.startsWith("#")) {
              // 旧格式: key 是标签，value 是颜色
              const hexColor = value.trim().toUpperCase();
              newLabels[hexColor] = key;
            }
          });

          state.colorLabels = newLabels;
          state.hasLoadedJson = true; // 标记已加载JSON
          // Set first color as active
          const keys = Object.keys(newLabels);
          if (keys.length > 0) {
            state.selectedBrushColor = keys[0];
            semanticCanvas.setBrushColor(state.selectedBrushColor);
          }
          renderLegend();
          renderUI(); // 重新渲染UI以更新工具栏状态
        }
      } catch (err) {
        Modal.error(
          'JSON 文件格式无效。<br><br>期望格式: <code class="text-primary-400">{ "#HEXCOLOR": "Label" }</code>',
          "格式错误",
        );
      }
    };
    reader.readAsText(file);
  }

  function handleDownloadTemplate() {
    // 使用新的JSON格式: { "#HEXCOLOR": "Label" }
    const template = {
      "#FF9966": "Grassland",
      "#3366FF": "Water",
      "#993333": "ConstructionLand",
      "#00CC66": "Woodland",
      "#CCCC99": "BareLand",
      "#333333": "Road",
      "#FFFF66": "ArableLand",
    };
    const dataStr =
      "data:text/json;charset=utf-8," +
      encodeURIComponent(JSON.stringify(template, null, 2));
    const downloadAnchorNode = document.createElement("a");
    downloadAnchorNode.setAttribute("href", dataStr);
    downloadAnchorNode.setAttribute("download", "legend_template.json");
    document.body.appendChild(downloadAnchorNode);
    downloadAnchorNode.click();
    downloadAnchorNode.remove();
  }

  // --- Download Generated Images ---
  function downloadImage(dataUrl, filename) {
    const downloadAnchorNode = document.createElement("a");
    downloadAnchorNode.setAttribute("href", dataUrl);
    downloadAnchorNode.setAttribute("download", filename);
    document.body.appendChild(downloadAnchorNode);
    downloadAnchorNode.click();
    downloadAnchorNode.remove();
  }

  function handleDownloadResult() {
    if (state.currentResult && state.currentResult.url) {
      const timestamp = new Date()
        .toISOString()
        .replace(/[:.]/g, "-")
        .slice(0, 19);
      downloadImage(
        state.currentResult.url,
        `synthesized_result_${timestamp}.png`,
      );
    }
  }

  function handleDownloadSemantic() {
    if (state.currentResult && state.currentResult.semanticUrl) {
      const timestamp = new Date()
        .toISOString()
        .replace(/[:.]/g, "-")
        .slice(0, 19);
      downloadImage(
        state.currentResult.semanticUrl,
        `semantic_map_${timestamp}.png`,
      );
    }
  }

  // --- Use Generated Result as Input ---
  /**
   * 获取带后缀的文件名
   * @param {string} originalName - 原始文件名
   * @param {number} counter - 迭代计数器
   * @returns {string} - 带后缀的文件名
   */
  function getIteratedFileName(originalName, counter) {
    if (!originalName) return `generated_${counter}.png`;

    // 移除扩展名
    const lastDot = originalName.lastIndexOf(".");
    const baseName =
      lastDot > 0 ? originalName.substring(0, lastDot) : originalName;
    const ext = lastDot > 0 ? originalName.substring(lastDot) : ".png";

    // 检查是否已经有_n后缀，如果有则替换
    const suffixMatch = baseName.match(/_(\d+)$/);
    if (suffixMatch) {
      // 已有后缀，替换为新的计数
      const baseWithoutSuffix = baseName.replace(/_\d+$/, "");
      return `${baseWithoutSuffix}_${counter}${ext}`;
    } else {
      // 没有后缀，添加新的
      return `${baseName}_${counter}${ext}`;
    }
  }

  /**
   * 将生成的结果图像作为输入原图
   */
  function handleUseResultAsInput() {
    if (!state.currentResult || !state.currentResult.url) {
      Toast.warning("没有可用的生成结果");
      return;
    }

    // 使用固定文件名
    const newFileName = "cache_baseimage.png";

    // 设置生成结果为新的输入图像
    state.baseImage = state.currentResult.url;
    state.baseImageFileName = newFileName;

    // 不清除currentResult，保留生成图像和语义图的显示
    // state.currentResult = null;

    // 强制更新 canvas 显示（即使URL相同）
    baseCanvas.imgSrc = null;
    baseCanvas.setBackgroundImage(state.baseImage);

    renderUI();
    Toast.success(`已将生成图像设为输入图像`);
  }

  /**
   * 将生成的语义图作为输入语义图
   */
  function handleUseSemanticAsInput() {
    if (!state.currentResult || !state.currentResult.semanticUrl) {
      Toast.warning("没有可用的生成语义图");
      return;
    }

    // 使用固定文件名
    const newFileName = "cache_semantic.png";

    // 设置生成结果为新的输入语义图
    state.uploadedSemantic = state.currentResult.semanticUrl;
    state.semanticFileName = newFileName;
    // 同时更新原始语义图
    state.originalSemantic = state.currentResult.semanticUrl;

    // 不清除currentResult，保留生成图像和语义图的显示
    // state.currentResult = null;

    // 强制更新 canvas 显示（即使URL相同）
    semanticCanvas.imgSrc = null;
    semanticCanvas.setBackgroundImage(state.uploadedSemantic, {
      preserveRects: false,
    });

    // 清除编辑层
    if (
      semanticCanvas.editCanvas.width > 0 &&
      semanticCanvas.editCanvas.height > 0
    ) {
      semanticCanvas.editCtx.clearRect(
        0,
        0,
        semanticCanvas.editCanvas.width,
        semanticCanvas.editCanvas.height,
      );
    }
    semanticCanvas.hasUserEdits = false;

    renderUI();
    Toast.success(`已将生成语义图设为输入语义图`);
  }

  // --- Add New Category ---
  /**
   * 生成与现有颜色有足够区分度的随机颜色
   * 使用HSL色彩空间确保颜色差异足够大
   */
  function generateDistinctColor(existingColors) {
    const existingHSLs = existingColors.map(hexToHSL);

    let attempts = 0;
    const maxAttempts = 100;

    while (attempts < maxAttempts) {
      // 随机生成HSL颜色，确保饱和度和亮度在合理范围内
      const h = Math.random() * 360;
      const s = 50 + Math.random() * 40; // 50-90%饱和度
      const l = 40 + Math.random() * 30; // 40-70%亮度

      // 检查与现有颜色的区分度
      let isDistinct = true;
      for (const existingHSL of existingHSLs) {
        const hDiff = Math.min(
          Math.abs(h - existingHSL.h),
          360 - Math.abs(h - existingHSL.h),
        );
        const sDiff = Math.abs(s - existingHSL.s);
        const lDiff = Math.abs(l - existingHSL.l);

        // 如果色相差异小于30度且亮度/饱和度差异也较小，则认为不够区分
        if (hDiff < 30 && sDiff < 20 && lDiff < 20) {
          isDistinct = false;
          break;
        }
      }

      if (isDistinct || existingColors.length === 0) {
        return hslToHex(h, s, l);
      }

      attempts++;
    }

    // 如果无法找到足够区分的颜色，返回一个随机颜色
    return hslToHex(Math.random() * 360, 70, 55);
  }

  function hexToHSL(hex) {
    // 移除#号
    hex = hex.replace("#", "");

    const r = parseInt(hex.substring(0, 2), 16) / 255;
    const g = parseInt(hex.substring(2, 4), 16) / 255;
    const b = parseInt(hex.substring(4, 6), 16) / 255;

    const max = Math.max(r, g, b);
    const min = Math.min(r, g, b);
    let h,
      s,
      l = (max + min) / 2;

    if (max === min) {
      h = s = 0;
    } else {
      const d = max - min;
      s = l > 0.5 ? d / (2 - max - min) : d / (max + min);

      switch (max) {
        case r:
          h = ((g - b) / d + (g < b ? 6 : 0)) * 60;
          break;
        case g:
          h = ((b - r) / d + 2) * 60;
          break;
        case b:
          h = ((r - g) / d + 4) * 60;
          break;
      }
    }

    return { h, s: s * 100, l: l * 100 };
  }

  function hslToHex(h, s, l) {
    s /= 100;
    l /= 100;

    const c = (1 - Math.abs(2 * l - 1)) * s;
    const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
    const m = l - c / 2;

    let r, g, b;

    if (h < 60) {
      r = c;
      g = x;
      b = 0;
    } else if (h < 120) {
      r = x;
      g = c;
      b = 0;
    } else if (h < 180) {
      r = 0;
      g = c;
      b = x;
    } else if (h < 240) {
      r = 0;
      g = x;
      b = c;
    } else if (h < 300) {
      r = x;
      g = 0;
      b = c;
    } else {
      r = c;
      g = 0;
      b = x;
    }

    const toHex = (n) => {
      const hex = Math.round((n + m) * 255).toString(16);
      return hex.length === 1 ? "0" + hex : hex;
    };

    return `#${toHex(r)}${toHex(g)}${toHex(b)}`.toUpperCase();
  }

  async function handleAddCategory() {
    // 检查是否已加载JSON文件
    if (!state.hasLoadedJson && Object.keys(state.colorLabels).length === 0) {
      Modal.warning(
        '请先上传 JSON 图例文件，或者先添加一个基础配置，以避免与语义图中已有颜色冲突。<br><br><span class="text-slate-500">建议：先下载模板 JSON 文件，根据您的语义图修改后上传。</span>',
        "需要图例文件",
      );
      return;
    }

    // 获取现有颜色
    const existingColors = Object.keys(state.colorLabels);

    // 生成新的区分度较高的颜色
    const newColor = generateDistinctColor(existingColors);

    // 提示用户输入类别名称
    const categoryName = await Modal.prompt(
      "为新地物类别命名，此颜色将用于语义图绘制。",
      "NewCategory",
      "添加新类别",
      "请输入类别名称...",
    );

    if (categoryName && categoryName.trim()) {
      // 添加到colorLabels
      state.colorLabels[newColor] = categoryName.trim();

      // 选中新添加的颜色
      state.selectedBrushColor = newColor;
      semanticCanvas.setBrushColor(newColor);

      // 重新渲染
      renderLegend();
      Toast.success(`已添加类别: ${categoryName.trim()}`);
    }
  }

  // --- Backend API Call ---
  async function generateImage() {
    // 在 RS_SEMANTIC_LAYOUT 模式下，根据是否有原图自动区分功能
    // 有原图 = Semantic Edit 模式（需要原图 + 语义图）
    // 无原图 = Layout Gen 模式（只需要语义/布局图）

    const hasBaseImage = !!state.baseImage;
    const isLayoutMode = state.mode === "RS_SEMANTIC_LAYOUT" && !hasBaseImage;

    // Validation based on mode
    if (state.mode === "RS_INPAINT") {
      if (!state.baseImage) {
        Modal.warning("请上传遥感原图作为生成基础。", "缺少原图");
        return;
      }
      if (!state.uploadedSemantic) {
        Modal.warning("请上传语义分割图。", "缺少语义图");
        return;
      }
    } else if (state.mode === "RS_SEMANTIC_LAYOUT") {
      // 语义图/布局图是必须的
      if (!state.uploadedSemantic) {
        Modal.warning("请上传语义图或布局图。", "缺少输入");
        return;
      }
    }

    state.isGenerating = true;
    state.generatingMode = state.mode; // 记录哪个模式正在生成
    renderGenerateBtn();
    renderLoadingState(true);
    // 隐藏下载按钮
    if (els.btnDownloadResult) els.btnDownloadResult.classList.add("hidden");
    if (els.btnDownloadSemantic)
      els.btnDownloadSemantic.classList.add("hidden");

    // 首次生成时显示模型加载提示横幅
    const isFirstGen = state.isFirstGeneration;
    if (isFirstGen) {
      ModelLoadingBanner.show();
    }

    try {
      let activeSemantic = state.uploadedSemantic;
      let rectMask = null;

      // In SEMANTIC_LAYOUT mode, check if user has made edits
      if (state.mode === "RS_SEMANTIC_LAYOUT") {
        if (semanticCanvas.hasEdits()) {
          // User has made edits, get merged canvas data (不包括虚线框)
          const canvasData = semanticCanvas.getCanvasData();
          if (canvasData) {
            activeSemantic = canvasData;
          } else {
            // Canvas data failed but user made edits - this shouldn't happen
            console.warn(
              "Canvas data unavailable despite edits, using original",
            );
          }
        }

        // 获取矩形mask数据（灰度图，虚线框内255，外部0）
        rectMask = semanticCanvas.getRectMaskData();
      }

      // Final validation
      if (!activeSemantic) {
        throw new Error("No semantic map available for generation.");
      }

      // 获取prompt
      const regionPrompt = els.regionPromptInput
        ? els.regionPromptInput.value.trim()
        : "";

      // 确定实际的生成模式
      // RS_SEMANTIC_LAYOUT 模式下：
      // - 有原图 = RS_SEMANTIC_EDIT（语义编辑模式）
      // - 无原图 = RS_LAYOUT_GEN（布局生成模式）
      let effectiveMode = state.mode;
      if (state.mode === "RS_SEMANTIC_LAYOUT") {
        effectiveMode = state.baseImage ? "RS_SEMANTIC_EDIT" : "RS_LAYOUT_GEN";
      }

      // Call Backend - 传递完整的图例配置、mask和prompt
      const response = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: effectiveMode,
          generate_mode: state.generateMode, // all, semantic, image
          base_image: state.baseImage,
          semantic_map: activeSemantic,
          original_semantic_map: state.originalSemantic, // 原始语义图（未编辑的）
          legend: state.colorLabels, // 传递完整的JSON图例配置
          rect_mask: rectMask, // 矩形区域mask（灰度图）
          region_prompt: regionPrompt, // 区域提示词
        }),
      });

      const data = await response.json();

      // 🔍 调试日志：检查后端返回的数据
      console.log("=== 后端返回数据 ===");
      console.log("success:", data.success);
      console.log("generate_mode:", data.generate_mode);
      console.log("image_url 存在:", !!data.image_url);
      console.log(
        "image_url 长度:",
        data.image_url ? data.image_url.length : 0,
      );
      console.log("semantic_url 存在:", !!data.semantic_url);
      console.log(
        "semantic_url 长度:",
        data.semantic_url ? data.semantic_url.length : 0,
      );
      console.log("=====================");

      if (!data.success) {
        throw new Error(data.error || "Generation failed");
      }

      const newResult = {
        id: Date.now().toString(),
        url: data.image_url,
        semanticUrl: data.semantic_url,
        timestamp: Date.now(),
        mode: state.mode,
        generateMode: state.generateMode,
        inputBase: state.baseImage,
        inputBaseFileName: state.baseImageFileName,
        inputSemantic: activeSemantic,
        inputSemanticFileName: state.semanticFileName,
        colorLabels: { ...state.colorLabels },
      };

      // 🔍 调试日志：检查 newResult
      console.log("=== newResult 对象 ===");
      console.log("newResult.url 存在:", !!newResult.url);
      console.log("newResult.semanticUrl 存在:", !!newResult.semanticUrl);
      console.log("newResult.generateMode:", newResult.generateMode);
      console.log("======================");

      state.currentResult = newResult;
      state.history.unshift(newResult);

      // 生成完成后，将输入语义图替换为原始语义图（保留矩形框）
      // 这样用户可以更好地查看原始语义图和生成语义图的区别
      if (state.mode === "RS_SEMANTIC_LAYOUT" && state.originalSemantic) {
        // 保存当前的矩形框列表
        const currentRects = semanticCanvas.rectBoundsList
          ? [...semanticCanvas.rectBoundsList]
          : [];

        // 设置原始语义图作为背景
        state.uploadedSemantic = state.originalSemantic;

        // 强制重新设置背景图（即使URL相同也要更新）
        // 先将imgSrc设为null，强制setBackgroundImage执行
        semanticCanvas.imgSrc = null;
        semanticCanvas.setBackgroundImage(state.originalSemantic, {
          preserveRects: true,
        });

        // 恢复矩形框（在setBackgroundImage的onload回调之后可能被清除）
        // 使用setTimeout确保在onload之后执行
        setTimeout(() => {
          if (currentRects.length > 0) {
            semanticCanvas.rectBoundsList = currentRects;
            semanticCanvas.redrawOverlay();
          }
          // 清除编辑层（用户的笔刷编辑）
          if (
            semanticCanvas.editCanvas.width > 0 &&
            semanticCanvas.editCanvas.height > 0
          ) {
            semanticCanvas.editCtx.clearRect(
              0,
              0,
              semanticCanvas.editCanvas.width,
              semanticCanvas.editCanvas.height,
            );
          }
          semanticCanvas.hasUserEdits = false;
        }, 100);
      }

      // 同步更新该模式的缓存
      saveModeState(state.mode);

      // ✅ 先将 isGenerating 设为 false，再调用 renderUI
      state.isGenerating = false;
      state.generatingMode = null;

      // 首次生成完成，更新状态
      if (isFirstGen) {
        state.isFirstGeneration = false;
        state.isModelReady = true;
        // 横幅会自动消失，这里只需要隐藏（如果还没消失的话）
        ModelLoadingBanner.hide(0);
        Toast.success("模型加载完成，后续生成将更快！", 4000);
      }

      renderLoadingState(false);
      renderUI();
      renderGenerateBtn();
    } catch (err) {
      console.error(err);
      Modal.error(`生成失败: ${err.message}`, "生成错误");
      // 错误时也需要重置状态和隐藏横幅
      state.isGenerating = false;
      state.generatingMode = null;
      if (isFirstGen) {
        ModelLoadingBanner.hide(0);
      }
      renderGenerateBtn();
      renderLoadingState(false);
    }
  }

  // --- Render Logic ---

  // 渲染加载状态
  function renderLoadingState(isLoading) {
    // 只有当前模式是正在生成的模式时才显示加载状态
    const shouldShowLoading = isLoading && state.generatingMode === state.mode;

    if (shouldShowLoading) {
      // 根据生成模式决定显示哪些加载动画
      const showImageLoading =
        state.generateMode === "all" || state.generateMode === "image";
      const showSemanticLoading =
        state.generateMode === "all" || state.generateMode === "semantic";

      // 处理合成图区域
      if (showImageLoading) {
        // 显示加载动画
        els.outputResultImg.classList.add("hidden");
        els.outputResultPlaceholder.classList.add("hidden");
        els.outputResultLoading.classList.remove("hidden");
        els.outputResultLoading.classList.add("flex");
      } else {
        // 显示空状态
        els.outputResultImg.classList.add("hidden");
        els.outputResultLoading.classList.add("hidden");
        els.outputResultLoading.classList.remove("flex");
        els.outputResultPlaceholder.classList.remove("hidden");
      }

      // 处理语义图区域
      if (showSemanticLoading) {
        // 显示加载动画
        els.outputSemanticImg.classList.add("hidden");
        els.outputSemanticPlaceholder.classList.add("hidden");
        els.outputSemanticLoading.classList.remove("hidden");
        els.outputSemanticLoading.classList.add("flex");
      } else {
        // 显示空状态
        els.outputSemanticImg.classList.add("hidden");
        els.outputSemanticLoading.classList.add("hidden");
        els.outputSemanticLoading.classList.remove("flex");
        els.outputSemanticPlaceholder.classList.remove("hidden");
      }
    } else {
      // 隐藏加载动画
      els.outputResultLoading.classList.add("hidden");
      els.outputResultLoading.classList.remove("flex");
      els.outputSemanticLoading.classList.add("hidden");
      els.outputSemanticLoading.classList.remove("flex");

      // 当切换到非生成模式时，确保显示正确的状态（placeholder或结果）
      // 这里不直接操作img和placeholder，让renderUI来处理
    }
  }

  function renderUI() {
    // Mode styling - using nav-btn class from CSS
    els.modeBtns.forEach((btn) => {
      const m = btn.dataset.mode;
      const iconBox = btn.querySelector(".icon-box");
      if (m === state.mode) {
        btn.className =
          "nav-btn active flex items-center gap-4 px-4 py-3.5 rounded-xl transition-all duration-300 border group text-left";
        iconBox.className =
          "icon-box w-11 h-11 rounded-xl flex items-center justify-center shrink-0 transition-all duration-300";
      } else {
        btn.className =
          "nav-btn flex items-center gap-4 px-4 py-3.5 rounded-xl transition-all duration-300 border group text-left border-transparent text-slate-400 hover:bg-white/5 hover:text-slate-200 hover:border-slate-700/50 hover:backdrop-blur-sm";
        iconBox.className =
          "icon-box w-11 h-11 rounded-xl flex items-center justify-center shrink-0 transition-all duration-300 bg-slate-800/30 text-slate-500 group-hover:bg-primary-500/10 group-hover:text-primary-400 group-hover:shadow-lg group-hover:shadow-primary-500/10";
      }
    });

    // Toggle Upload Sections - Base image is always visible but optional in RS_SEMANTIC_LAYOUT
    // 在合并后的模式中，Base image 是可选的
    els.sectionBaseImage.classList.remove("hidden");

    // 显示/隐藏 "(可选)" 标签
    if (els.baseImageOptional) {
      if (state.mode === "RS_SEMANTIC_LAYOUT") {
        els.baseImageOptional.classList.remove("hidden");
      } else {
        els.baseImageOptional.classList.add("hidden");
      }
    }

    // Toolbar Visibility - visible in RS_SEMANTIC_LAYOUT mode
    // 在RS_SEMANTIC_LAYOUT模式下始终显示工具栏
    // 但只有上传了语义图和JSON后，编辑工具才可用
    const isEditable = state.mode === "RS_SEMANTIC_LAYOUT";
    const canEdit = state.uploadedSemantic && state.hasLoadedJson;

    if (isEditable) {
      els.toolbar.classList.remove("hidden");
      // 根据是否可以编辑来设置canvas的readOnly状态
      semanticCanvas.readOnly = !canEdit || state.editorTool === "mouse";
    } else {
      els.toolbar.classList.add("hidden");
      semanticCanvas.readOnly = true;
    }

    // 显示/隐藏Prompt区域（仅在可编辑模式下显示）
    if (els.promptSection) {
      if (isEditable && canEdit) {
        els.promptSection.classList.remove("hidden");
      } else {
        els.promptSection.classList.add("hidden");
      }
    }

    // 显示/隐藏生成模式选择区域（仅在RS_SEMANTIC_LAYOUT模式下显示）
    if (els.generateModeSection) {
      if (state.mode === "RS_SEMANTIC_LAYOUT") {
        els.generateModeSection.classList.remove("hidden");
      } else {
        els.generateModeSection.classList.add("hidden");
      }
    }

    // 更新生成模式按钮样式
    renderGenerateModeButtons();

    // 如果没有同时提供语义图和JSON，在控制台提示
    if (isEditable && !canEdit) {
      if (!state.uploadedSemantic && !state.hasLoadedJson) {
        console.log("语义图编辑功能已禁用：请上传语义图和JSON图例文件");
      } else if (!state.uploadedSemantic) {
        console.log("语义图编辑功能已禁用：请上传语义图");
      } else {
        console.log("语义图编辑功能已禁用：请上传JSON图例文件");
      }
    }

    // Update file path display in sidebar
    if (state.uploadedSemantic && state.semanticFileName) {
      if (els.filePathSemantic) els.filePathSemantic.classList.remove("hidden");
      if (els.filePathSemantic) els.filePathSemantic.classList.add("flex");
      if (els.fileNameSemantic)
        els.fileNameSemantic.textContent = state.semanticFileName;
      if (els.uploadPlaceholderSemantic)
        els.uploadPlaceholderSemantic.classList.add("hidden");
    } else {
      if (els.filePathSemantic) els.filePathSemantic.classList.add("hidden");
      if (els.filePathSemantic) els.filePathSemantic.classList.remove("flex");
      if (els.uploadPlaceholderSemantic)
        els.uploadPlaceholderSemantic.classList.remove("hidden");
    }

    if (state.baseImage && state.baseImageFileName) {
      if (els.filePathBase) els.filePathBase.classList.remove("hidden");
      if (els.filePathBase) els.filePathBase.classList.add("flex");
      if (els.fileNameBase)
        els.fileNameBase.textContent = state.baseImageFileName;
      if (els.uploadPlaceholderBase)
        els.uploadPlaceholderBase.classList.add("hidden");
    } else {
      if (els.filePathBase) els.filePathBase.classList.add("hidden");
      if (els.filePathBase) els.filePathBase.classList.remove("flex");
      if (els.uploadPlaceholderBase)
        els.uploadPlaceholderBase.classList.remove("hidden");
    }

    // Mode Display Text
    let modeText = state.mode.replace("RS_", "").replace(/_/g, " ");
    if (modeText === "INPAINT") modeText = "AI GEN";
    if (modeText === "SEMANTIC LAYOUT") {
      // 根据是否有原图显示不同的模式名称
      modeText = state.baseImage ? "SEMANTIC EDIT" : "LAYOUT GEN";
    }
    els.modeDisplay.innerText = modeText;

    // Update Canvases background based on mode
    // 始终使用 state.baseImage 和 state.uploadedSemantic 来显示输入区域
    // 这样当用户点击"作为输入"时，workspace中的输入区域会正确更新
    const displayBase = state.baseImage;
    const displaySemantic = state.uploadedSemantic;

    // 在 RS_SEMANTIC_LAYOUT 模式下，无论是否有原图都显示四个面板
    // 根据 generateMode 决定显示哪些结果
    const hasBaseImage = !!state.baseImage;

    // 所有模式都显示四个面板
    els.boxSourceImageWrapper.classList.remove("hidden");
    els.boxInputSemanticWrapper.classList.remove("hidden");
    els.boxResultWrapper.classList.remove("hidden");
    els.boxSemanticCheckWrapper.classList.remove("hidden");

    // 更新标签
    if (els.inputSemanticLabel) {
      if (state.mode === "RS_SEMANTIC_LAYOUT" && !hasBaseImage) {
        els.inputSemanticLabel.innerText = "Layout Input";
      } else {
        els.inputSemanticLabel.innerText = "Source Semantic";
      }
    }

    // 确保网格结构正确 - 回复到正确位置
    // Row 1: Source Image, Input Semantic
    // Row 2: Synthesized Result, Semantic Check
    if (!els.row1.contains(els.boxSourceImageWrapper)) {
      els.row1.insertBefore(els.boxSourceImageWrapper, els.row1.firstChild);
    }
    if (!els.row1.contains(els.boxInputSemanticWrapper)) {
      els.row1.appendChild(els.boxInputSemanticWrapper);
    }
    if (!els.row2.contains(els.boxResultWrapper)) {
      els.row2.insertBefore(els.boxResultWrapper, els.row2.firstChild);
    }
    if (!els.row2.contains(els.boxSemanticCheckWrapper)) {
      els.row2.appendChild(els.boxSemanticCheckWrapper);
    }

    // 更新 canvas 背景
    // 对于baseCanvas，直接更新
    baseCanvas.setBackgroundImage(displayBase);
    baseCanvas.readOnly = true;

    // 对于semanticCanvas，在RS_SEMANTIC_LAYOUT模式下需要保留矩形框
    // 只有当语义图URL发生变化时才更新（setBackgroundImage内部会检查）
    // 在RS_SEMANTIC_LAYOUT模式下，即使重新设置相同的URL，也应该保留矩形框
    const shouldPreserveRects =
      state.mode === "RS_SEMANTIC_LAYOUT" && state.uploadedSemantic;
    semanticCanvas.setBackgroundImage(displaySemantic, {
      preserveRects: shouldPreserveRects,
    });

    // Update Results based on generateMode
    const res = state.currentResult;
    const currentGenMode = res?.generateMode || state.generateMode;

    // 🔍 调试日志：渲染逻辑检查
    console.log("=== renderUI 渲染检查 ===");
    console.log("state.currentResult 存在:", !!res);
    console.log("state.isGenerating:", state.isGenerating);
    console.log("state.generatingMode:", state.generatingMode);
    console.log("state.mode:", state.mode);
    console.log("currentGenMode:", currentGenMode);
    if (res) {
      console.log("res.url 存在:", !!res.url);
      console.log("res.semanticUrl 存在:", !!res.semanticUrl);
      console.log("res.generateMode:", res.generateMode);
    }
    console.log("==========================");

    // 判断当前模式是否正在生成
    const isCurrentModeGenerating =
      state.isGenerating && state.generatingMode === state.mode;

    // 根据生成模式显示/隐藏结果
    if (res && !isCurrentModeGenerating) {
      // 根据 generateMode 决定显示哪些结果
      const showImage = currentGenMode === "all" || currentGenMode === "image";
      const showSemantic =
        currentGenMode === "all" || currentGenMode === "semantic";

      // 检查URL是否有效（非空且有内容）
      const hasValidImageUrl = res.url && res.url.length > 0;
      const hasValidSemanticUrl = res.semanticUrl && res.semanticUrl.length > 0;

      // 显示合成图片
      if (showImage && hasValidImageUrl) {
        els.outputResultImg.src = res.url;
        els.outputResultImg.classList.remove("hidden");
        els.outputResultPlaceholder.classList.add("hidden");
        // 只有在不生成时才显示下载按钮和作为输入按钮
        if (els.btnDownloadResult && !state.isGenerating) {
          els.btnDownloadResult.classList.remove("hidden");
        } else if (els.btnDownloadResult) {
          els.btnDownloadResult.classList.add("hidden");
        }
        if (els.btnUseResultAsInput && !state.isGenerating) {
          els.btnUseResultAsInput.classList.remove("hidden");
        } else if (els.btnUseResultAsInput) {
          els.btnUseResultAsInput.classList.add("hidden");
        }
      } else {
        els.outputResultImg.classList.add("hidden");
        els.outputResultPlaceholder.classList.remove("hidden");
        if (els.btnDownloadResult) {
          els.btnDownloadResult.classList.add("hidden");
        }
        if (els.btnUseResultAsInput) {
          els.btnUseResultAsInput.classList.add("hidden");
        }
      }

      // 显示语义图
      if (showSemantic && hasValidSemanticUrl) {
        els.outputSemanticImg.src = res.semanticUrl;
        els.outputSemanticImg.classList.remove("hidden");
        els.outputSemanticPlaceholder.classList.add("hidden");
        // 只有在不生成时才显示下载按钮和作为输入按钮
        if (els.btnDownloadSemantic && !state.isGenerating) {
          els.btnDownloadSemantic.classList.remove("hidden");
        } else if (els.btnDownloadSemantic) {
          els.btnDownloadSemantic.classList.add("hidden");
        }
        if (els.btnUseSemanticAsInput && !state.isGenerating) {
          els.btnUseSemanticAsInput.classList.remove("hidden");
        } else if (els.btnUseSemanticAsInput) {
          els.btnUseSemanticAsInput.classList.add("hidden");
        }
      } else {
        els.outputSemanticImg.classList.add("hidden");
        els.outputSemanticPlaceholder.classList.remove("hidden");
        if (els.btnDownloadSemantic) {
          els.btnDownloadSemantic.classList.add("hidden");
        }
        if (els.btnUseSemanticAsInput) {
          els.btnUseSemanticAsInput.classList.add("hidden");
        }
      }
    } else if (!isCurrentModeGenerating) {
      els.outputResultImg.classList.add("hidden");
      els.outputResultPlaceholder.classList.remove("hidden");
      els.outputSemanticImg.classList.add("hidden");
      els.outputSemanticPlaceholder.classList.remove("hidden");
      // 隐藏下载按钮和作为输入按钮
      if (els.btnDownloadResult) {
        els.btnDownloadResult.classList.add("hidden");
      }
      if (els.btnDownloadSemantic) {
        els.btnDownloadSemantic.classList.add("hidden");
      }
      if (els.btnUseResultAsInput) {
        els.btnUseResultAsInput.classList.add("hidden");
      }
      if (els.btnUseSemanticAsInput) {
        els.btnUseSemanticAsInput.classList.add("hidden");
      }
    }

    renderLegend();
    renderToolbar();
    renderHistory();

    // 根据工具选择和模式更新canvas区域的可点击状态
    // AI Gen模式：始终保持canvas可点击
    // Semantic and Layout模式：只有选择鼠标工具时canvas才可点击
    const shouldBeClickable =
      state.mode === "RS_INPAINT" ||
      (state.mode === "RS_SEMANTIC_LAYOUT" && state.editorTool === "mouse");

    if (shouldBeClickable) {
      // 使canvas区域可点击
      if (els.boxSourceImageWrapper) {
        const sourceBox =
          els.boxSourceImageWrapper.querySelector(".canvas-box");
        if (sourceBox) {
          sourceBox.classList.add("canvas-box-clickable");
          sourceBox.style.cursor = "pointer";
        }
      }
      if (els.boxInputSemanticWrapper) {
        const semanticBox =
          els.boxInputSemanticWrapper.querySelector(".canvas-box");
        if (semanticBox) {
          semanticBox.classList.add("canvas-box-clickable");
          semanticBox.style.cursor = "pointer";
        }
      }
    } else {
      // 移除可点击样式
      if (els.boxSourceImageWrapper) {
        const sourceBox =
          els.boxSourceImageWrapper.querySelector(".canvas-box");
        if (sourceBox) {
          sourceBox.classList.remove("canvas-box-clickable");
          sourceBox.style.cursor = "";
        }
      }
      if (els.boxInputSemanticWrapper) {
        const semanticBox =
          els.boxInputSemanticWrapper.querySelector(".canvas-box");
        if (semanticBox) {
          semanticBox.classList.remove("canvas-box-clickable");
          semanticBox.style.cursor = "";
        }
      }
    }
  }

  function renderGenerateBtn() {
    // 只要有任何模式正在生成，就禁用按钮
    if (state.isGenerating) {
      els.btnGenerate.classList.add(
        "bg-slate-800",
        "text-slate-500",
        "cursor-not-allowed",
      );
      els.btnGenerate.classList.remove(
        "bg-gradient-to-r",
        "from-emerald-600",
        "to-emerald-500",
      );
      // 如果当前模式是正在生成的模式，显示"Synthesizing..."
      // 否则显示"Generating..."表示其他模式在生成
      if (state.generatingMode === state.mode) {
        els.generateIcon.className = "fas fa-circle-notch fa-spin";
        els.generateText.innerText = "Synthesizing...";
      } else {
        els.generateIcon.className = "fas fa-hourglass-half";
        els.generateText.innerText = "Waiting...";
      }
      els.btnGenerate.disabled = true;
    } else {
      els.btnGenerate.classList.remove(
        "bg-slate-800",
        "text-slate-500",
        "cursor-not-allowed",
      );
      els.btnGenerate.classList.add(
        "bg-gradient-to-r",
        "from-emerald-600",
        "to-emerald-500",
      );
      els.generateIcon.className = "fas fa-bolt";
      els.generateText.innerText = "Generate";
      els.btnGenerate.disabled = false;
    }
  }

  // 渲染生成模式按钮样式
  function renderGenerateModeButtons() {
    const modes = ["all", "semantic", "image"];
    modes.forEach((mode) => {
      const btn = document.querySelector(`[data-gen-mode="${mode}"]`);
      if (!btn) return;

      if (state.generateMode === mode) {
        btn.className =
          "gen-mode-btn flex-1 px-3 py-2.5 rounded-lg text-xs font-semibold tracking-tight transition-all duration-300 border cursor-pointer bg-primary-500/20 text-primary-400 border-primary-500/40";
      } else {
        btn.className =
          "gen-mode-btn flex-1 px-3 py-2.5 rounded-lg text-xs font-semibold tracking-tight transition-all duration-300 border cursor-pointer bg-slate-800/50 text-slate-400 border-slate-700/50 hover:bg-slate-700/50 hover:text-slate-300";
      }
    });
  }

  function renderLegend() {
    els.legendContainer.innerHTML = "";

    // 在 AI Gen 模式下隐藏添加类别按钮
    if (els.btnAddCategory) {
      if (state.mode === "RS_INPAINT") {
        els.btnAddCategory.classList.add("hidden");
      } else {
        els.btnAddCategory.classList.remove("hidden");
      }
    }

    if (Object.keys(state.colorLabels).length === 0) {
      els.legendEmpty.classList.remove("hidden");
      return;
    }
    els.legendEmpty.classList.add("hidden");

    Object.entries(state.colorLabels).forEach(([color, label]) => {
      const item = document.createElement("div");
      const isActive = state.selectedBrushColor === color;

      item.className = `legend-item ${isActive ? "active" : ""}`;

      // 点击选中颜色
      item.onclick = (e) => {
        // 如果点击的是编辑按钮或删除按钮，不触发选中
        if (
          e.target.closest(".legend-edit-btn") ||
          e.target.closest(".legend-delete-btn")
        ) {
          return;
        }
        state.selectedBrushColor = color;
        semanticCanvas.setBrushColor(color);
        renderLegend();
      };

      item.innerHTML = `
                <div class="color-swatch" style="background-color: ${color}"></div>
                <div class="flex-1 min-w-0">
                    <div class="text-xs text-slate-600 font-mono tracking-wider mb-0.5">${color}</div>
                    <div class="label text-base font-medium truncate">${label}</div>
                </div>
                <div class="flex items-center gap-1">
                  ${
                    isActive
                      ? '<i class="fas fa-check text-primary-400 text-sm mr-1"></i>'
                      : ""
                  }
                  <button class="legend-edit-btn w-6 h-6 rounded flex items-center justify-center text-slate-500 hover:text-primary-400 hover:bg-slate-700/50 transition-all" title="编辑类别名称">
                    <i class="fas fa-edit text-xs"></i>
                  </button>
                  <button class="legend-delete-btn w-6 h-6 rounded flex items-center justify-center text-slate-500 hover:text-rose-400 hover:bg-rose-500/10 transition-all" title="删除类别">
                    <i class="fas fa-times text-xs"></i>
                  </button>
                </div>
            `;

      // 编辑按钮事件
      const editBtn = item.querySelector(".legend-edit-btn");
      if (editBtn) {
        editBtn.onclick = async (e) => {
          e.stopPropagation();
          const newName = await Modal.prompt(
            `修改类别 <span class="text-primary-400">${label}</span> 的名称`,
            label,
            "编辑类别",
            "请输入新名称...",
          );
          if (newName && newName.trim()) {
            state.colorLabels[color] = newName.trim();
            renderLegend();
            Toast.success(`已更新类别名称`);
          }
        };
      }

      // 删除按钮事件
      const deleteBtn = item.querySelector(".legend-delete-btn");
      if (deleteBtn) {
        deleteBtn.onclick = async (e) => {
          e.stopPropagation();
          const confirmed = await Modal.confirm(
            `确定要删除类别 <span class="text-rose-400 font-medium">"${label}"</span> 吗？<br><br><span class="text-slate-500 text-xs">此操作不会影响已绘制的内容</span>`,
            "删除确认",
          );
          if (confirmed) {
            delete state.colorLabels[color];
            // 如果删除的是当前选中的颜色，选择第一个颜色
            if (state.selectedBrushColor === color) {
              const keys = Object.keys(state.colorLabels);
              if (keys.length > 0) {
                state.selectedBrushColor = keys[0];
                semanticCanvas.setBrushColor(state.selectedBrushColor);
              }
            }
            renderLegend();
            Toast.success(`已删除类别: ${label}`);
          }
        };
      }

      els.legendContainer.appendChild(item);
    });
  }

  function renderToolbar() {
    // 检查是否可以使用编辑工具（需要语义图和JSON）
    const canEdit = state.uploadedSemantic && state.hasLoadedJson;

    // Update active state of buttons (matches React with poly tool added)
    const tools = ["mouse", "brush", "poly", "rect", "eraser", "fill"];
    tools.forEach((t) => {
      const btn = document.getElementById(`btn-tool-${t}`);
      if (!btn) return;

      const isActive = state.editorTool === t;

      // 鼠标工具总是启用，其他工具需要检查canEdit
      const isDisabled = t !== "mouse" && !canEdit;

      if (isActive) {
        // Determine color based on tool
        let color;
        if (t === "mouse") {
          color =
            "bg-gradient-to-br from-blue-500 to-blue-600 text-white shadow-lg shadow-blue-500/30";
        } else if (t === "eraser") {
          color =
            "bg-gradient-to-br from-rose-500 to-rose-600 text-white shadow-lg shadow-rose-500/30";
        } else if (t === "fill") {
          color =
            "bg-gradient-to-br from-amber-500 to-amber-600 text-white shadow-lg shadow-amber-500/30";
        } else {
          color =
            "bg-gradient-to-br from-primary-500 to-primary-600 text-white shadow-lg shadow-primary-500/30";
        }
        btn.className = `tool-btn w-11 h-11 rounded-xl flex items-center justify-center transition-all duration-200 ${color}`;
        btn.disabled = false;
      } else {
        if (isDisabled) {
          // 禁用状态
          btn.className =
            "tool-btn w-11 h-11 rounded-xl flex items-center justify-center transition-all duration-200 text-slate-600 bg-slate-800/30 cursor-not-allowed opacity-40";
          btn.disabled = true;
        } else {
          // 启用但未选中状态
          btn.className =
            "tool-btn w-11 h-11 rounded-xl flex items-center justify-center transition-all duration-200 text-slate-400 hover:bg-slate-700/50 hover:text-slate-200";
          btn.disabled = false;
        }
      }
    });

    // Slider Visibility (only for brush and eraser, matches React)
    if (state.editorTool === "brush" || state.editorTool === "eraser") {
      els.sliderContainer.classList.remove("hidden");
      els.sliderLabel.innerText = state.editorTool;
      els.sliderInput.value = getActiveSize();
      els.sliderValue.innerText = getActiveSize() + "px";
    } else {
      els.sliderContainer.classList.add("hidden");
    }
  }

  function renderHistory() {
    els.historyContainer.innerHTML = "";
    if (state.history.length === 0) {
      els.historyEmpty.classList.remove("hidden");
      els.historyContainer.appendChild(els.historyEmpty);
      return;
    }
    els.historyEmpty.classList.add("hidden");

    state.history.forEach((res) => {
      const isSelected = state.currentResult?.id === res.id;
      const borderClass = isSelected
        ? "border-primary-500 scale-105 z-10 shadow-lg shadow-primary-500/20"
        : "border-slate-700/50 opacity-60 hover:opacity-100 hover:border-slate-600";

      // 在生成过程中禁用history点击
      const disabledClass = state.isGenerating
        ? "pointer-events-none opacity-40"
        : "";

      const el = document.createElement("div");
      el.className = `history-item h-full aspect-square rounded-xl border-2 overflow-hidden relative group cursor-pointer shrink-0 transition-all duration-300 ${borderClass} ${disabledClass}`;

      // 只有在不生成时才能点击
      if (!state.isGenerating) {
        el.onclick = () => {
          state.currentResult = res;
          // 同时恢复 generateMode 以确保正确显示
          if (res.generateMode) {
            state.generateMode = res.generateMode;
          }
          // 恢复历史记录时清除矩形框
          semanticCanvas.clearRectMask();
          // 同时恢复inputs状态
          if (res.inputBase) {
            state.baseImage = res.inputBase;
            state.baseImageFileName =
              res.inputBaseFileName || "restored_base.png";
            baseCanvas.setBackgroundImage(res.inputBase);
          }
          if (res.inputSemantic) {
            state.uploadedSemantic = res.inputSemantic;
            state.semanticFileName =
              res.inputSemanticFileName || "restored_semantic.png";
            // 恢复历史时不保留矩形框
            semanticCanvas.setBackgroundImage(res.inputSemantic, {
              preserveRects: false,
            });
          }
          if (res.colorLabels) {
            state.colorLabels = { ...res.colorLabels };
            state.hasLoadedJson = Object.keys(res.colorLabels).length > 0;
          }
          renderUI();
        };
      }

      // 使用合成图URL或语义图URL作为缩略图（优先使用有效的URL）
      const thumbnailUrl =
        res.url && res.url.length > 0 ? res.url : res.semanticUrl;
      el.innerHTML = `
        <img src="${thumbnailUrl}" class="w-full h-full object-cover" alt="History" />
        <div class="absolute inset-x-0 bottom-0 h-1/3 bg-gradient-to-t from-black/60 to-transparent pointer-events-none"></div>
        ${
          state.isGenerating
            ? '<div class="absolute inset-0 bg-black/30 flex items-center justify-center"><i class="fas fa-lock text-slate-400"></i></div>'
            : ""
        }
      `;
      els.historyContainer.appendChild(el);
    });
  }

  // --- Event Listeners ---

  // File Uploads
  const handleFile = (file, type) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (e) => {
      const data = e.target.result;
      if (type === "base") {
        state.baseImage = data;
        state.baseImageFileName = file.name;
        // 重置迭代计数器和原始文件名（用户上传了新文件）
        state.iterationCounter = 0;
        state.originalBaseFileName = file.name;
        // 清除当前结果，确保workspace显示同步更新
        state.currentResult = null;
        // 立即更新baseCanvas显示
        baseCanvas.setBackgroundImage(data);
      } else {
        // 保存旧的语义图状态，用于判断是否需要清除矩形框
        const hadPreviousSemantic = !!state.uploadedSemantic;

        state.uploadedSemantic = data;
        state.semanticFileName = file.name;
        // 保存原始语义图（未编辑的）
        state.originalSemantic = data;
        // 重置迭代计数器和原始文件名（用户上传了新文件）
        state.iterationCounter = 0;
        state.originalSemanticFileBaseName = file.name;
        // 清除当前结果，确保workspace显示同步更新
        state.currentResult = null;

        // 立即更新semanticCanvas显示
        // 注意：setBackgroundImage会清除矩形框，这是预期行为（新图片）
        semanticCanvas.setBackgroundImage(data);
      }
      renderUI();
    };
    reader.readAsDataURL(file);
  };

  els.fileInputSemantic.onchange = (e) => {
    handleFile(e.target.files[0], "semantic");
    e.target.value = "";
  };

  els.fileInputBase.onchange = (e) => {
    handleFile(e.target.files[0], "base");
    e.target.value = "";
  };

  if (els.fileInputJson) {
    els.fileInputJson.onchange = (e) => {
      handleJsonUpload(e.target.files[0]);
      e.target.value = "";
    };
  }

  // Prompt input handler
  if (els.regionPromptInput) {
    els.regionPromptInput.oninput = (e) => {
      state.regionPrompt = e.target.value;
    };
  }

  // Mode Switch
  els.modeBtns.forEach((btn) => {
    btn.onclick = () => {
      switchMode(btn.dataset.mode);
    };
  });

  // Generate Mode Selection
  const genModeHandler = (mode) => {
    state.generateMode = mode;
    renderGenerateModeButtons();
    renderUI();
  };

  if (els.btnGenAll) {
    els.btnGenAll.onclick = () => genModeHandler("all");
  }
  if (els.btnGenSemantic) {
    els.btnGenSemantic.onclick = () => genModeHandler("semantic");
  }
  if (els.btnGenImage) {
    els.btnGenImage.onclick = () => genModeHandler("image");
  }

  // Download Template
  if (els.btnDownloadTemplate) {
    els.btnDownloadTemplate.onclick = handleDownloadTemplate;
  }

  // Generate Button
  els.btnGenerate.onclick = generateImage;

  // Toolbar Tools
  els.btnToolMouse.onclick = () => {
    state.editorTool = "mouse";
    semanticCanvas.setTool("mouse");
    semanticCanvas.readOnly = true; // 鼠标模式下禁用绘制
    renderToolbar();
    renderUI(); // 更新UI以反映工具变化
  };

  els.btnToolBrush.onclick = () => {
    if (state.uploadedSemantic && state.hasLoadedJson) {
      state.editorTool = "brush";
      semanticCanvas.setTool("brush");
      semanticCanvas.readOnly = false; // 启用绘制
      renderToolbar();
      renderUI(); // 更新UI以反映工具变化
    }
  };

  if (els.btnToolPoly) {
    els.btnToolPoly.onclick = () => {
      if (state.uploadedSemantic && state.hasLoadedJson) {
        state.editorTool = "poly";
        semanticCanvas.setTool("poly");
        semanticCanvas.readOnly = false; // 启用绘制
        renderToolbar();
        renderUI(); // 更新UI以反映工具变化
      }
    };
  }

  els.btnToolRect.onclick = () => {
    if (state.uploadedSemantic && state.hasLoadedJson) {
      state.editorTool = "rect";
      semanticCanvas.setTool("rect");
      semanticCanvas.readOnly = false; // 启用绘制
      renderToolbar();
      renderUI(); // 更新UI以反映工具变化
    }
  };

  els.btnToolEraser.onclick = () => {
    if (state.uploadedSemantic && state.hasLoadedJson) {
      state.editorTool = "eraser";
      semanticCanvas.setTool("eraser");
      semanticCanvas.readOnly = false; // 启用绘制
      renderToolbar();
      renderUI(); // 更新UI以反映工具变化
    }
  };

  // Fill Tool Button
  if (els.btnToolFill) {
    els.btnToolFill.onclick = () => {
      if (state.uploadedSemantic && state.hasLoadedJson) {
        state.editorTool = "fill";
        semanticCanvas.setTool("fill");
        semanticCanvas.readOnly = false; // 启用绘制
        renderToolbar();
        renderUI(); // 更新UI以反映工具变化
      }
    };
  }

  // Clear Rectangle Mask Button
  if (els.btnClearRect) {
    els.btnClearRect.onclick = clearRectMask;
  }

  // Clear All Button
  els.btnClear.onclick = clearCanvasEdits;

  // Slider
  els.sliderInput.oninput = (e) => setActiveSize(e.target.value);

  // Download Buttons
  if (els.btnDownloadResult) {
    els.btnDownloadResult.onclick = handleDownloadResult;
  }
  if (els.btnDownloadSemantic) {
    els.btnDownloadSemantic.onclick = handleDownloadSemantic;
  }

  // Use as Input Buttons
  if (els.btnUseResultAsInput) {
    els.btnUseResultAsInput.onclick = handleUseResultAsInput;
  }
  if (els.btnUseSemanticAsInput) {
    els.btnUseSemanticAsInput.onclick = handleUseSemanticAsInput;
  }

  // Add Category Button
  if (els.btnAddCategory) {
    els.btnAddCategory.onclick = handleAddCategory;
  }

  // Remove Image Buttons
  if (els.btnRemoveBase) {
    els.btnRemoveBase.onclick = (e) => {
      e.stopPropagation(); // 阻止事件冒泡到file input
      e.preventDefault();
      removeBaseImage();
    };
  }
  if (els.btnRemoveSemantic) {
    els.btnRemoveSemantic.onclick = (e) => {
      e.stopPropagation(); // 阻止事件冒泡到file input
      e.preventDefault();
      removeSemanticImage();
    };
  }

  // 添加点击canvas区域上传图片的功能
  // AI Gen模式：始终允许点击上传
  // Semantic and Layout模式：只有选择鼠标工具时才能点击上传
  if (els.boxSourceImageWrapper) {
    els.boxSourceImageWrapper.addEventListener("click", (e) => {
      // AI Gen模式下始终允许点击上传
      if (state.mode === "RS_INPAINT") {
        els.fileInputBase.click();
      }
      // Semantic and Layout模式下，只有选择鼠标工具时才能上传
      else if (
        state.mode === "RS_SEMANTIC_LAYOUT" &&
        state.editorTool === "mouse"
      ) {
        els.fileInputBase.click();
      }
    });
  }

  if (els.boxInputSemanticWrapper) {
    els.boxInputSemanticWrapper.addEventListener("click", (e) => {
      // AI Gen模式下始终允许点击上传
      if (state.mode === "RS_INPAINT") {
        els.fileInputSemantic.click();
      }
      // Semantic and Layout模式下，只有选择鼠标工具时才能上传
      else if (
        state.mode === "RS_SEMANTIC_LAYOUT" &&
        state.editorTool === "mouse"
      ) {
        els.fileInputSemantic.click();
      }
    });
  }

  // Initialize UI
  resetAll();
});
