# __init__.py

# ==============================================================================
# 1. CustomDualEncoderInpaintPipeline
# ==============================================================================
from .CustomDualEncoderInpaintPipeline import (
    CustomDualEncoderInpaintPipeline,
    round_to_multiple_of_8,
    get_clip_features_path,
    class_names_openearthmap,
    vaihingen_colors,
    lut_colors_openearthmap
)

# ==============================================================================
# 2. MaskgetPipeline
# ==============================================================================
from .MaskgetPipeline import (
    MaskgetPipeline,
    get_class_info_for_dataset,
    FOREGROUND_KEYWORDS,
    BACKGROUND_KEYWORDS
)

# ==============================================================================
# 3. T2L Inference (Flux T2L)
# ==============================================================================
from .t2l_inference import (
    # Core Inference Functions
    run_t2l_inference,
    run_t2l_inference_no_save,
    load_pipeline_with_lora,
    generate_image_with_finetuned_model,
    generate_image_with_finetuned_model_no_save,
    
    # Data Processing & Setup
    process_semantic_image_for_inference,
    create_inference_processor,
    
    # Mask Generation Strategies
    generate_random_mask,
    generate_class_mask,
    generate_square_mask,
    generate_rectangle_mask,
    generate_connected_component_mask,
    generate_multi_class_bounding_box_mask,
    add_square_patches_for_new_classes_in_unmasked_area,
    
    # Decoding & Post-processing
    decode_colored_to_semantic,
    generate_change_mask_from_semantic_diff,
    
    # Utilities & Visualization
    rgb_to_class_id,
    get_class_name,
    convert_class_info_to_string_format,
    create_color_legend,
    save_semantic_map,
    visualize_comparison,
    get_priority_colors
)

# ==============================================================================
# Define __all__ for 'from package import *'
# ==============================================================================
__all__ = [
    # CustomDualEncoderInpaintPipeline
    "CustomDualEncoderInpaintPipeline",
    "round_to_multiple_of_8",
    "get_clip_features_path",
    "class_names_openearthmap",
    "vaihingen_colors",
    "lut_colors_openearthmap",
    
    # MaskgetPipeline
    "MaskgetPipeline",
    "get_class_info_for_dataset",
    "FOREGROUND_KEYWORDS",
    "BACKGROUND_KEYWORDS",
    
    # T2L Inference
    "run_t2l_inference",
    "run_t2l_inference_no_save",
    "load_pipeline_with_lora",
    "generate_image_with_finetuned_model",
    "generate_image_with_finetuned_model_no_save",
    "process_semantic_image_for_inference",
    "create_inference_processor",
    "generate_random_mask",
    "generate_class_mask",
    "generate_square_mask",
    "generate_rectangle_mask",
    "generate_connected_component_mask",
    "generate_multi_class_bounding_box_mask",
    "add_square_patches_for_new_classes_in_unmasked_area",
    "decode_colored_to_semantic",
    "generate_change_mask_from_semantic_diff",
    "rgb_to_class_id",
    "get_class_name",
    "convert_class_info_to_string_format",
    "create_color_legend",
    "save_semantic_map",
    "visualize_comparison",
    "get_priority_colors"
]
