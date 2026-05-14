import streamlit as st
from PIL import Image
import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
import gc
import os
import requests
from pathlib import Path

# Custom CSS for modern styling
st.markdown("""
    <style>
    /* Main container styling */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Custom card styling */
    .custom-card {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        padding: 2rem;
        box-shadow: 0 10px 40px rgba(0,0,0,0.1);
        backdrop-filter: blur(10px);
        margin-bottom: 1rem;
    }
    
    /* Title styling */
    .gradient-title {
        background: linear-gradient(120deg, #fff, #e0e0e0);
        background-clip: text;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Subtitle styling */
    .subtitle {
        text-align: center;
        color: #f0f0f0;
        font-size: 1.1rem;
        margin-bottom: 2rem;
        opacity: 0.9;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(102,126,234,0.4);
    }
    
    /* Text area styling */
    .stTextArea textarea {
        border-radius: 10px;
        border: 1px solid #e0e0e0;
        font-family: 'Courier New', monospace;
        font-size: 14px;
        background: white;
    }
    
    /* Image container styling */
    .image-container {
        border-radius: 15px;
        overflow: hidden;
        box-shadow: 0 5px 20px rgba(0,0,0,0.2);
        transition: transform 0.3s ease;
    }
    
    .image-container:hover {
        transform: scale(1.02);
    }
    
    /* Footer styling */
    .footer {
        text-align: center;
        padding: 1rem;
        color: #f0f0f0;
        font-size: 0.9rem;
        margin-top: 2rem;
    }
    
    /* Info box styling */
    .info-box {
        background: rgba(255, 255, 255, 0.9);
        border-left: 4px solid #667eea;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
    }
    
    /* Success message styling */
    .stSuccess {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# Page configuration
st.set_page_config(
    page_title="Document to Markdown Converter",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Sidebar content
with st.sidebar:
    st.markdown("""
        <div style="text-align: center; padding: 1rem;">
            <h3 style="color: white;">⚡ Features</h3>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
        <div style="color: white;">
            - 🚀 Fast conversion<br>
            - 📝 Accurate Markdown output<br>
            - 🖼️ Support for multiple formats<br>
            - 💾 Easy download<br>
            - 🔒 Privacy focused
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("""
        <div class="info-box">
            <strong>💡 Tips:</strong><br>
            • Use clear, high-resolution images<br>
            • Ensure good lighting<br>
            • Supported formats: PNG, JPG, JPEG
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("""
        <div class="info-box">
            <strong>📌 Model Info:</strong><br>
            Using Qwen2-VL-2B-Instruct<br>
            Fine-tuned for document conversion
        </div>
    """, unsafe_allow_html=True)

# Main title
st.markdown('<div class="gradient-title">📄 Document to Markdown</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Convert your documents to clean, structured Markdown format instantly</div>', unsafe_allow_html=True)

INSTRUCTION = "Convert this document image to Markdown format with proper structure, headings, lists, and tables."

# Option for model source
model_option = st.radio(
    "Select Model Source:",
    ["Use Qwen2-VL-2B-Instruct (HuggingFace)", "Use Fine-tuned Model (if available locally)"],
    horizontal=True,
    help="Choose which model to use for conversion"
)

@st.cache_resource
def load_model(model_choice):
    try:
        with st.spinner("🔄 Loading model..."):
            # Clear memory
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Progress indicators
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            if model_choice == "Use Qwen2-VL-2B-Instruct (HuggingFace)":
                model_name = "Qwen/Qwen2-VL-2B-Instruct"
                status_text.text(f"📥 Loading {model_name}...")
                progress_bar.progress(20)
                
                # Load model from HuggingFace
                model = Qwen2VLForConditionalGeneration.from_pretrained(
                    model_name,
                    torch_dtype=torch.float32,
                    device_map="cpu",
                    trust_remote_code=True,
                    low_cpu_mem_usage=True
                )
                
                status_text.text("🔧 Loading processor...")
                progress_bar.progress(60)
                
                processor = AutoProcessor.from_pretrained(
                    model_name,
                    trust_remote_code=True
                )
            else:
                # Try to load local fine-tuned model
                local_path = "./document-to-markdown-vlm-qlora"
                status_text.text(f"📥 Looking for local model at {local_path}...")
                progress_bar.progress(20)
                
                if os.path.exists(local_path):
                    model = Qwen2VLForConditionalGeneration.from_pretrained(
                        local_path,
                        torch_dtype=torch.float32,
                        device_map="cpu",
                        trust_remote_code=True,
                        low_cpu_mem_usage=True
                    )
                    
                    processor = AutoProcessor.from_pretrained(
                        local_path,
                        trust_remote_code=True
                    )
                else:
                    st.warning("Local fine-tuned model not found. Falling back to base model...")
                    model_name = "Qwen/Qwen2-VL-2B-Instruct"
                    model = Qwen2VLForConditionalGeneration.from_pretrained(
                        model_name,
                        torch_dtype=torch.float32,
                        device_map="cpu",
                        trust_remote_code=True,
                        low_cpu_mem_usage=True
                    )
                    
                    processor = AutoProcessor.from_pretrained(
                        model_name,
                        trust_remote_code=True
                    )
            
            status_text.text("✅ Model loaded successfully!")
            progress_bar.progress(100)
            
            # Clear progress indicators
            progress_bar.empty()
            status_text.empty()
            
            return model, processor
    except Exception as e:
        st.error(f"❌ Model loading failed: {str(e)}")
        st.info("💡 Try selecting the HuggingFace model option above.")
        return None, None

# Main content area
uploaded = st.file_uploader(
    "", 
    type=["png", "jpg", "jpeg"],
    label_visibility="collapsed"
)

if uploaded:
    # Create two columns for image and output
    col1, col2 = st.columns([1, 1.5], gap="large")
    
    # Left column - Image
    with col1:
        st.markdown("### 🖼️ Uploaded Document")
        image = Image.open(uploaded).convert("RGB")
        st.markdown('<div class="image-container">', unsafe_allow_html=True)
        st.image(image, use_column_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Image info
        st.markdown(f"""
            <div class="info-box">
                <strong>📊 Image Info:</strong><br>
                Size: {image.size[0]} x {image.size[1]} pixels<br>
                Format: {uploaded.type.upper()}
            </div>
        """, unsafe_allow_html=True)
    
    # Right column - Output
    with col2:
        st.markdown("### 📝 Markdown Output")
        
        with st.spinner("🔄 Loading model..."):
            model, processor = load_model(model_option)
        
        if model and processor:
            with st.spinner("✨ Generating Markdown..."):
                try:
                    # Progress tracking
                    progress_placeholder = st.empty()
                    progress_placeholder.info("🔍 Analyzing document structure...")
                    
                    conversation = [{
                        "role": "user",
                        "content": [{"type": "image"}, {"type": "text", "text": INSTRUCTION}]
                    }]
                    
                    progress_placeholder.info("📝 Processing image with AI...")
                    
                    text = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
                    inputs = processor(text=[text], images=[image], return_tensors="pt")
                    
                    progress_placeholder.info("🤖 Generating Markdown output...")
                    
                    with torch.no_grad():
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=512,
                            do_sample=False,
                            temperature=0.1,
                            top_p=0.9
                        )
                    
                    progress_placeholder.success("✅ Generation complete!")
                    progress_placeholder.empty()
                    
                    result = processor.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                    
                    # Display result with formatting
                    st.text_area("", result, height=400, key="output_area")
                    
                    # Download buttons row
                    col_btn1, col_btn2 = st.columns(2)
                    with col_btn1:
                        st.download_button(
                            label="📥 Download Markdown",
                            data=result,
                            file_name="document_output.md",
                            mime="text/markdown",
                            use_container_width=True
                        )
                    
                    with col_btn2:
                        if st.button("📋 Click to Select Text", use_container_width=True):
                            st.info("You can now select and copy the text above (Ctrl+C / Cmd+C)")
                    
                    # Success message
                    st.balloons()
                    st.success("✨ Document converted successfully!")
                    
                except Exception as e:
                    st.error(f"❌ Generation failed: {str(e)}")
                    st.info("💡 Please try again with a clearer image or different format.")
        else:
            st.error("❌ Failed to load the model. Please select the HuggingFace model option above.")
            if st.button("🔄 Retry Loading Model"):
                st.rerun()

# Footer
st.markdown("---")
st.markdown("""
    <div class="footer">
        <p>Powered by Qwen2-VL-2B-Instruct | Document to Markdown Converter</p>
        <p style="font-size: 0.8rem;">⚡ Fast • 🔒 Secure • 📝 Accurate</p>
    </div>
""", unsafe_allow_html=True)
