import streamlit as st
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForVision2Seq
import gc
import warnings
warnings.filterwarnings('ignore')

# Page config must be first
st.set_page_config(
    page_title="Document to Markdown Converter",
    page_icon="📄",
    layout="wide"
)

# Custom CSS for styling
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    .main-title {
        text-align: center;
        padding: 2rem;
        background: linear-gradient(120deg, #fff, #e0e0e0);
        background-clip: text;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: bold;
        margin-bottom: 0;
    }
    
    .subtitle {
        text-align: center;
        color: #f0f0f0;
        margin-bottom: 2rem;
    }
    
    .info-box {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
        border-left: 4px solid #667eea;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(102,126,234,0.4);
    }
    
    .success-message {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    
    .footer {
        text-align: center;
        padding: 1rem;
        color: #f0f0f0;
        margin-top: 2rem;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="main-title">📄 Document to Markdown</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Convert your documents to clean Markdown format</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### 🚀 Features")
    st.markdown("""
    - ✅ Fast conversion
    - ✅ Accurate OCR
    - ✅ Markdown output
    - ✅ Easy download
    """)
    
    st.markdown("---")
    st.markdown("### 💡 Tips")
    st.markdown("""
    - Use clear images
    - Good lighting helps
    - PNG/JPG supported
    """)
    
    st.markdown("---")
    st.markdown("### 📊 Status")
    status_placeholder = st.empty()

# Model selection
model_option = st.selectbox(
    "Select Model (for better performance):",
    ["Microsoft/trocr-base-printed", "microsoft/trocr-base-handwritten", "Facebook/nougat-small"],
    help="Choose a model based on your document type"
)

INSTRUCTION = "Convert this document image to Markdown format with proper structure."

@st.cache_resource
def load_model(model_name):
    try:
        with st.spinner(f"🔄 Loading {model_name}..."):
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Load processor and model
            processor = AutoProcessor.from_pretrained(model_name)
            model = AutoModelForVision2Seq.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True
            )
            
            return model, processor
    except Exception as e:
        st.error(f"❌ Failed to load model: {str(e)}")
        return None, None

# File uploader with proper label
uploaded = st.file_uploader(
    "Choose an image file",
    type=["png", "jpg", "jpeg"],
    help="Upload a clear image of your document"
)

if uploaded:
    # Display image
    image = Image.open(uploaded).convert("RGB")
    
    col1, col2 = st.columns([1, 1.5], gap="large")
    
    with col1:
        st.markdown("### 📷 Original Document")
        st.image(image, width=400)
        
        # Image info
        st.markdown(f"""
        <div class="info-box">
            <strong>Image Details:</strong><br>
            Size: {image.size[0]} x {image.size[1]}<br>
            Format: {uploaded.type}
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("### 📝 Markdown Output")
        
        # Load model
        model, processor = load_model(model_option)
        
        if model and processor:
            with st.spinner("✨ Generating Markdown..."):
                try:
                    # Update status
                    status_placeholder.info("🔄 Processing image...")
                    
                    # Process the image
                    pixel_values = processor(images=image, return_tensors="pt").pixel_values
                    
                    # Generate
                    with torch.no_grad():
                        generated_ids = model.generate(
                            pixel_values,
                            max_new_tokens=512,
                            num_beams=1,
                            early_stopping=True
                        )
                    
                    # Decode
                    result = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                    
                    # Clear status
                    status_placeholder.empty()
                    
                    # Display result
                    text_area = st.text_area("", result, height=400, key="output")
                    
                    # Buttons
                    col_btn1, col_btn2 = st.columns(2)
                    with col_btn1:
                        st.download_button(
                            label="💾 Download Markdown",
                            data=result,
                            file_name="document.md",
                            mime="text/markdown"
                        )
                    
                    with col_btn2:
                        if st.button("📋 Copy Text"):
                            st.info("Text selected! Press Ctrl+C to copy")
                    
                    # Success message
                    st.markdown('<div class="success-message">✅ Document converted successfully!</div>', unsafe_allow_html=True)
                    st.balloons()
                    
                except Exception as e:
                    st.error(f"❌ Conversion failed: {str(e)}")
                    st.info("Try a different model or clearer image")
        else:
            st.error("❌ Model failed to load. Please refresh and try again.")
            if st.button("🔄 Retry"):
                st.rerun()

# Footer
st.markdown("---")
st.markdown('<div class="footer">Powered by Transformers 🤗 | Fast & Accurate Document Conversion</div>', unsafe_allow_html=True)
