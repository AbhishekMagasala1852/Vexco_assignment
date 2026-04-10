"""
Example usage of the reasoning adapter
"""

from reasoning_adapter import ReasoningAdapter

def main():
    """Demonstrate reasoning adapter capabilities"""
    
    print("="*60)
    print("REASONING ADAPTER DEMO")
    print("="*60)
    
    # Initialize adapter
    adapter = ReasoningAdapter()
    
    print(f"\n📦 Available modules: {adapter.get_available_modules()}")
    
    # Test queries
    test_queries = [
        "What is 25 * 4 + 10?",
        "Calculate the average of 15, 20, and 25",
        "Is this contract legally binding without a signature?",
        "What are my rights as a tenant?",
        "How do I sort a list in Python?",
        "Write a function to find prime numbers",
        "What causes climate change?",
        "Explain the scientific method",
        "What is the capital of France?",
        "How does photosynthesis work?"
    ]
    
    results = []
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"❓ Query: {query}")
        print(f"{'='*60}")
        
        result = adapter.reason(query)
        
        print(f"📊 Query Type: {result['query_type'].upper()}")
        print(f"🎯 Confidence: {result['confidence']:.2f}")
        print(f"🔧 Strategy: {result['reasoning_strategy']}")
        print(f"\n📝 Result:\n{result['result']}")
        print(f"\n🔗 Reasoning Chain: {' → '.join(result['reasoning_chain'])}")
        
        results.append(result)
    
    # Summary statistics
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    
    type_counts = {}
    for r in results:
        qtype = r['query_type']
        type_counts[qtype] = type_counts.get(qtype, 0) + 1
    
    for qtype, count in type_counts.items():
        print(f"  {qtype.upper()}: {count} queries")
    
    avg_confidence = sum(r['confidence'] for r in results) / len(results)
    print(f"\n  Average confidence: {avg_confidence:.2f}")
    
    print("\n✅ Demo complete!")

if __name__ == "__main__":
    main()