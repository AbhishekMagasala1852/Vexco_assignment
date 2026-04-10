"""
Example usage of the document ingestion system
"""

from ingestion_pipeline import DocumentIngestionPipeline

def create_sample_document():
    """Create a sample document for testing"""
    sample_text = """
    Artificial Intelligence and Machine Learning: A Comprehensive Overview
    
    Introduction
    
    Artificial Intelligence (AI) has revolutionized modern computing in unprecedented ways.
    Machine Learning, a subset of AI, enables systems to learn from data without explicit programming.
    Deep learning models, particularly transformers, have achieved remarkable results in natural language processing.
    
    Key Innovations
    
    The attention mechanism is the key innovation behind transformer models.
    This mechanism allows models to focus on relevant parts of the input when generating output.
    Self-attention, multi-head attention, and positional encodings are crucial components.
    
    Large Language Models
    
    Large Language Models (LLMs) like GPT, LLaMA, and Claude demonstrate emergent abilities with scale.
    These systems can perform tasks they weren't explicitly trained for, showing generalization.
    Few-shot learning, chain-of-thought reasoning, and instruction following are notable capabilities.
    
    Applications and Impact
    
    AI applications span healthcare, finance, education, and entertainment.
    Natural language processing enables chatbots, translation, and content generation.
    Computer vision powers facial recognition, autonomous vehicles, and medical imaging.
    
    Future Directions
    
    Research continues on making AI more efficient, interpretable, and aligned with human values.
    Multimodal models combining text, image, and audio are emerging as the next frontier.
    """
    
    with open("sample_document.txt", "w", encoding='utf-8') as f:
        f.write(sample_text)
    
    print("Sample document created: sample_document.txt")

def main():
    """Main demonstration function"""
    
    # Create sample document
    create_sample_document()
    
    # Initialize pipeline
    print("\n" + "="*60)
    print("DOCUMENT INGESTION PIPELINE DEMO")
    print("="*60)
    
    pipeline = DocumentIngestionPipeline(window_size=2000, overlap=300)
    
    # Ingest document
    print("\n📄 Step 1: Ingesting document...")
    pipeline.ingest_document("sample_document.txt")
    
    # Show statistics
    print("\n📊 Step 2: Ingestion Statistics")
    stats = pipeline.get_statistics()
    for key, value in stats.items():
        print(f"   {key}: {value}")
    
    # Test queries
    print("\n🔍 Step 3: Testing Queries")
    print("-" * 40)
    
    test_queries = [
        "What are transformer models?",
        "Explain the attention mechanism",
        "What are Large Language Models?",
        "Applications of AI in healthcare"
    ]
    
    for query in test_queries:
        print(f"\n❓ Query: {query}")
        print("-" * 40)
        result = pipeline.query(query, level='all')
        print(result)
        print("\n" + "="*40)
    
    # Test different retrieval levels
    print("\n🎯 Step 4: Testing Different Retrieval Levels")
    print("-" * 40)
    
    query = "machine learning algorithms"
    
    for level in ['raw', 'summary', 'keywords', 'all']:
        print(f"\n📊 Level: {level.upper()}")
        result = pipeline.query(query, level=level)
        # Extract just the score from result
        score_line = [line for line in result.split('\n') if 'Relevance Score' in line]
        if score_line:
            print(score_line[0])
        else:
            print("Score not found")
    
    print("\n✅ Demo complete!")

if __name__ == "__main__":
    main()