"""
A4 IR HW - Inverted Index Builder (raw tf, with df)
Author: Nacim Osman

Builds inverted index from preprocessed files created by A3_IR.py
Uses raw term frequency (no normalization) and calculates document frequency.
"""

import os
import json
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone

def read_preprocessed_file(filepath):
    """Read preprocessed tokens from a text file"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            if content:
                return content.split()
            return []
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return []

def build_inverted_index(input_dir):
    """
    Build inverted index from preprocessed files in input_dir
    Returns: (inverted_index, doc_frequencies, doc_metadata)
    """
    inverted_index = defaultdict(dict)
    doc_metadata = {}
    total_tokens = 0
    
    files = []
    for filename in os.listdir(input_dir):
        if filename.endswith('.txt'):
            filepath = os.path.join(input_dir, filename)
            if os.path.isfile(filepath):
                files.append((filename, filepath))
    
    files.sort()  # consistent ordering
    
    print(f"Processing {len(files)} files from {input_dir}")
    
    for doc_id, filepath in files:
        tokens = read_preprocessed_file(filepath)
        if not tokens:
            continue
            
        doc_length = len(tokens)
        total_tokens += doc_length
        
        doc_metadata[doc_id] = {
            "path": os.path.abspath(filepath),
            "length": doc_length
        }
        
        term_counts = Counter(tokens)
        
        for term, tf in term_counts.items():
            inverted_index[term][doc_id] = tf
        
        print(f"  {doc_id}: {doc_length} tokens, {len(term_counts)} unique terms")
    
    doc_frequencies = {}
    for term, postings in inverted_index.items():
        doc_frequencies[term] = len(postings)
    
    return dict(inverted_index), doc_frequencies, doc_metadata, total_tokens

def save_index_json(inverted_index, doc_frequencies, doc_metadata, total_tokens, input_dir, output_path):
    """Save inverted index to JSON format"""
    terms_data = {}
    for term, postings in inverted_index.items():
        sorted_postings = sorted(postings.items())
        terms_data[term] = {
            "df": doc_frequencies[term],
            "postings": [[doc_id, tf] for doc_id, tf in sorted_postings]
        }
    
    index_data = {
        "meta": {
            "doc_count": len(doc_metadata),
            "term_count": len(inverted_index),
            "total_tokens": total_tokens,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "input_dir": os.path.abspath(input_dir)
        },
        "docs": doc_metadata,
        "terms": terms_data
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(index_data, f, indent=2, ensure_ascii=False)
    
    print(f"\nIndex saved to: {output_path}")

def load_index_json(input_path):
    """Load inverted index from JSON file"""
    with open(input_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def print_index_summary(inverted_index, doc_frequencies, doc_metadata, total_tokens):
    """Print summary statistics of the inverted index"""
    print(f"\n=== Inverted Index Summary ===")
    print(f"Total documents: {len(doc_metadata)}")
    print(f"Vocabulary size: {len(inverted_index)}")
    print(f"Total tokens: {total_tokens}")
    
    total_postings = sum(len(postings) for postings in inverted_index.values())
    print(f"Total postings: {total_postings}")
    
    if inverted_index:
        avg_postings = total_postings / len(inverted_index)
        print(f"Average postings per term: {avg_postings:.2f}")

def print_sample_terms(inverted_index, doc_frequencies, num_terms=15):
    """Print sample terms from the inverted index"""
    print(f"\n=== Sample Terms (first {num_terms}) ===")
    print(f"{'Term':<20} {'DF':<4} {'Postings (doc:tf)'}")
    print("-" * 70)
    
    for i, (term, postings) in enumerate(sorted(inverted_index.items())):
        if i >= num_terms:
            break
        
        df = doc_frequencies[term]
        postings_list = []
        for doc_id, tf in sorted(postings.items()):
            postings_list.append(f"{doc_id}:{tf}")
        
        postings_str = ", ".join(postings_list)
        if len(postings_str) > 45:
            postings_str = postings_str[:42] + "..."
        
        print(f"{term:<20} {df:<4} {postings_str}")

def print_high_df_terms(inverted_index, doc_frequencies, num_terms=10):
    """Print terms with highest document frequency"""
    print(f"\n=== Top {num_terms} Terms by Document Frequency ===")
    print(f"{'Term':<20} {'DF':<4} {'Total TF'}")
    print("-" * 35)
    
    terms_by_df = []
    for term, postings in inverted_index.items():
        df = doc_frequencies[term]
        total_tf = sum(postings.values())
        terms_by_df.append((df, term, total_tf))
    
    terms_by_df.sort(key=lambda x: (-x[0], x[1]))
    
    for df, term, total_tf in terms_by_df[:num_terms]:
        print(f"{term:<20} {df:<4} {total_tf}")

def create_sample_data(output_dir):
    """Create sample preprocessed files for testing"""
    os.makedirs(output_dir, exist_ok=True)
    
    sample_docs = {
        "doc01.txt": "data scienc machin learn algorithm data process inform retriev",
        "doc02.txt": "inform retriev search engin index document data",
        "doc03.txt": "data mine pattern discoveri data analyz machin learn",
        "doc04.txt": "machin learn classif regress data scienc algorithm",
        "doc05.txt": "search engin inform retriev system index document"
    }
    
    for filename, content in sample_docs.items():
        filepath = os.path.join(output_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
    
    print(f"Created {len(sample_docs)} sample files in {output_dir}")

def main():
    parser = argparse.ArgumentParser(
        description="Build inverted index from preprocessed files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python A4_IR.py --input-dir preprocessed_files --output index.json
  python A4_IR.py --load index.json --inspect
  python A4_IR.py --sample-data sample_files
        """
    )
    
    parser.add_argument('--input-dir', 
                       help='Directory containing preprocessed .txt files')
    parser.add_argument('--output', default='inverted_index.json',
                       help='Output JSON file (default: inverted_index.json)')
    parser.add_argument('--load', 
                       help='Load and inspect existing index file')
    parser.add_argument('--inspect', action='store_true',
                       help='Show detailed index statistics and samples')
    parser.add_argument('--sample-data', 
                       help='Create sample preprocessed files in specified directory')
    
    args = parser.parse_args()
    
    if args.sample_data:
        create_sample_data(args.sample_data)
        return
    
    if args.load:
        try:
            print(f"Loading index from: {args.load}")
            index_data = load_index_json(args.load)
            
            meta = index_data["meta"]
            terms = index_data["terms"]
            docs = index_data["docs"]
            
            print(f"\nLoaded index created: {meta['created_utc']}")
            print(f"From directory: {meta['input_dir']}")
            print(f"Documents: {meta['doc_count']}")
            print(f"Vocabulary: {meta['term_count']}")
            print(f"Total tokens: {meta['total_tokens']}")
            
            if args.inspect:
                inv_idx = {}
                doc_freq = {}
                for term, data in terms.items():
                    inv_idx[term] = {doc_id: tf for doc_id, tf in data["postings"]}
                    doc_freq[term] = data["df"]
                
                print_sample_terms(inv_idx, doc_freq)
                print_high_df_terms(inv_idx, doc_freq)
            
        except Exception as e:
            print(f"Error loading index: {e}")
        return
    
    if not args.input_dir:
        print("Error: --input-dir is required to build a new index")
        print("Use --help for usage information")
        return
    
    if not os.path.exists(args.input_dir):
        print(f"Error: Directory '{args.input_dir}' does not exist")
        return
    
    print(f"Building inverted index from: {args.input_dir}")
    
    try:
        inverted_index, doc_frequencies, doc_metadata, total_tokens = build_inverted_index(args.input_dir)
        
        if not inverted_index:
            print("No terms found in preprocessed files")
            return
        
        save_index_json(inverted_index, doc_frequencies, doc_metadata, total_tokens, args.input_dir, args.output)
        
        print_index_summary(inverted_index, doc_frequencies, doc_metadata, total_tokens)
        
        if args.inspect:
            print_sample_terms(inverted_index, doc_frequencies)
            print_high_df_terms(inverted_index, doc_frequencies)
        
    except Exception as e:
        print(f"Error building index: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
