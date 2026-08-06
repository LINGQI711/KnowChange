# utils/__init__.py

# ==============================================================================
# 1. From generate_colorful_single.py (Image Processing, Pipelines, Visualization)
# ==============================================================================
# ==============================================================================
# 0. From flair.py (FLAIR Dataset Constants and Functions)
# ==============================================================================
from .flair import (
    # Constants
    REPLACE_CLASSES,
    FREQ_CLASSES,
    CLASSES_NAMES,
    PROMPTS_START,
    
    # Functions
    little_mask,
    getMaskedObjects,
    saveRaster
)
from .generate_colorful_single import (
    # Constants
    DEFAULT_CLASS_INFO,
    class_names,
    lut_colors_flair,
    class_names_openearthmap,
    lut_colors_openearthmap,
    
    random_drop_classes,
    # Model Loading
    load_models,
    load_models_with_diffusers_lora,

    # Image Processing & Logic
    semantic_to_rgb,
    prepare_pipeline_inputs,
    create_targeted_semantic_mask,
    create_multiple_targeted_semantic_masks,
    create_random_square_mask_and_replace,
    replace_area_by_mask,
    extract_class_mask_numpy,
    generate_dynamic_replacement_specs,
    get_default_replacement_specs,
    # Visualization & Saving
    save_results,
    save_image_as_tif,
    save_single_band_tif,
    save_tensor_as_image,
    convert_tif_to_png_for_display,
    create_color_legend,
    save_classification_legend,
    print_semantic_change_stats,
    create_experiment_results_report,
    visualize_changes_on_generated_image,
    create_change_visualization,
    generate_unique_filename,
    
)

# ==============================================================================
# 2. From skysa_load.py (Dataset Loading, Class Info, Conversion)
# ==============================================================================
from .skysa_load import (
    # Class Info Constants
    class_info_openearthmap,
    class_info_Vaihingen,
    class_info_DeepGlobe,
    class_info_flair,
    class_info_gid,
    class_info_combined,
    dataset_type_get,
    save_experiment_results,
    colorize_semantic_map,
    # Logic
    convert_semantic_map_to_combined,
    build_class_info_for_image,
    build_extended_class_info,
    load_jsonl_map,
    save_used_classes_legend,
    save_visualization_pair,
    convert_pipeline_class_info_to_t2l_format,
    save_dataset_sample
)

# ==============================================================================
# 3. From Img2PPT.py (PPT Generation Tool)
# ==============================================================================
from .Img2PPT import (
    create_ppt_from_images,
    read_vlm_info,
    main as ppt_cli_main,
    FOLDER_PATH,
    OUTPUT_FOLDER
)
from .SemanticMapProcessor import(
    SemanticMapProcessor
)
# ==============================================================================
# Define __all__ for 'from utils import *'
# ==============================================================================
__all__ = [
    # --- generate_colorful_single ---
    # --- flair ---
    "flair",
    "REPLACE_CLASSES",
    "FREQ_CLASSES",
    "CLASSES_NAMES",
    "PROMPTS_START",
    "little_mask",
    "getMaskedObjects",
    "saveRaster",
    "DEFAULT_CLASS_INFO",
    "class_names",
    "lut_colors_flair",
    "class_names_openearthmap",
    "lut_colors_openearthmap",
    "load_models",
    "load_models_with_diffusers_lora",
    "semantic_to_rgb",
    "prepare_pipeline_inputs",
    "create_targeted_semantic_mask",
    "create_multiple_targeted_semantic_masks",
    "create_random_square_mask_and_replace",
    "replace_area_by_mask",
    "extract_class_mask_numpy",
    "generate_dynamic_replacement_specs",
    "get_default_replacement_specs",
    "convert_openearthmap_to_flair_semantic",
    "process_single_image_geographic_targeted",
    "process_single_image_custom_pipeline",
    "save_results",
    "save_image_as_tif",
    "save_single_band_tif",
    "save_tensor_as_image",
    "convert_tif_to_png_for_display",
    "create_color_legend",
    "save_classification_legend",
    "print_semantic_change_stats",
    "create_experiment_results_report",
    "visualize_changes_on_generated_image",
    "create_change_visualization",
    "generate_unique_filename",
    "SemanticMapProcessor",
    # --- skysa_load ---
    "class_info_openearthmap",
    "class_info_Vaihingen",
    "class_info_DeepGlobe",
    "class_info_flair",
    "class_info_gid",
    "class_info_combined",
    "convert_semantic_map_to_combined",
    "build_class_info_for_image",
    "build_extended_class_info",
    "load_jsonl_map",
    "save_used_classes_legend",

    # --- Img2PPT ---
    "create_ppt_from_images",
    "read_vlm_info",
    "ppt_cli_main",
    "FOLDER_PATH",
    "OUTPUT_FOLDER"
]
