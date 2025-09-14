import json
import csv
import re
import numpy as np
import matplotlib.pyplot as plt
from rank_bm25 import BM25Okapi
import unicodedata
from collections import Counter
import math
import time
from datetime import datetime

# I. CHUẨN BỊ DỮ LIỆU

# 1. HÀM TIỀN XỬ LÝ DỮ LIỆU
def preprocess_text(text):
    text = text.lower()
    text = unicodedata.normalize('NFC', text)
    replacements = {
        'blhs': 'bộ luật hình sự', 'tths': 'tố tụng hình sự', 'bltths': 'bộ luật tố tụng hình sự',
        'vksnd': 'viện kiểm sát nhân dân', 'tand': 'toà án nhân dân', 'ubnd': 'ủy ban nhân dân',
        'hđxx': 'hội đồng xét xử'
    }
    for abb, full_text in replacements.items():
        text = text.replace(abb, full_text)
    text = re.sub(r'[^a-z0-9\sàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenize_text(text):
    """Tokenize text thành list các từ để sử dụng với BM25"""
    return preprocess_text(text).split()

# 2. TẢI DỮ LIỆU BỘ LUẬT
def load_laws_from_new_format(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        laws_db = json.load(f)

    law_corpus = []
    law_tokenized_corpus = []
    law_ids = []
    law_lookup_dict = {}

    for law in laws_db:
        law_id = law['id']
        actual_content = law.get('content', '')

        for _ in range(3): 
            if isinstance(actual_content, str):
                try:
                    actual_content = json.loads(actual_content)
                except json.JSONDecodeError:
                    break
            else:
                break

        if isinstance(actual_content, dict):
            final_content = actual_content.get('info', '')
        elif isinstance(actual_content, str):
            final_content = actual_content
        else:
            final_content = ''

        law_type_str = law.get('type', '').lower()
        full_law_name = f"bộ luật {law_type_str}"
        
        article_number_match = re.search(r'\d+', law.get('article', ''))
        article_number = int(article_number_match.group(0)) if article_number_match else 0

        full_text = f"điều {article_number} {law['title']} {full_law_name}: {final_content}"
        processed_text = preprocess_text(full_text)
        tokenized_text = tokenize_text(full_text)
        
        law_corpus.append(processed_text)
        law_tokenized_corpus.append(tokenized_text)
        law_ids.append(law_id)
        
        if article_number > 0:
            lookup_key = (article_number, law_type_str)
            law_lookup_dict[lookup_key] = law_id

    return law_corpus, law_tokenized_corpus, law_ids, law_lookup_dict

# III. ĐÁNH GIÁ MÔ HÌNH

# 1. TẠO TẬP DỮ LIỆU NHÃN
def load_ground_truth_from_csv(filepath, law_lookup_dict):
    ground_truth_dict = {}
    try:
        with open(filepath, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    case_id_str = row.get('case_id', '').strip()
                    article_str = row.get('article', '').strip()
                    if not case_id_str or not article_str: continue

                    case_id = int(case_id_str)
                    article_number = int(article_str)
                    law_type = row.get('type', '').strip().lower()

                    lookup_key = (article_number, law_type)
                    law_id = law_lookup_dict.get(lookup_key)

                    if law_id:
                        if case_id not in ground_truth_dict:
                            ground_truth_dict[case_id] = []
                        if law_id not in ground_truth_dict[case_id]:
                            ground_truth_dict[case_id].append(law_id)
                    else:
                        print(f"Warning: Could not find law_id for case {case_id}, article {article_number}, type '{law_type}'")
                except (ValueError, TypeError) as e:
                    print(f"Warning: Skipping invalid row in CSV: {row}. Error: {e}")
                    continue
    except FileNotFoundError:
        print(f"Error: Labeled data file not found at {filepath}")
        return {}
    return ground_truth_dict

def load_cases(filepath, case_ids):
    try:
        with open(filepath, 'r', encoding='utf-8-sig') as f:
            all_cases = json.load(f)
    except FileNotFoundError:
        print(f"Error: Cases file not found at {filepath}")
        return {}

    cases_to_evaluate = {}
    for case in all_cases:
        if case['id'] in case_ids:
            cases_to_evaluate[case['id']] = case['text']
    return cases_to_evaluate

# --- HÀM BM25 THAY THẾ TF-IDF ---
def build_bm25_model(tokenized_corpus):
    """
    Xây dựng mô hình BM25 từ corpus đã được tokenize
    """
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25

def get_top_k_predictions_bm25(case_text, bm25_model, law_ids, k):
    """
    Lấy top K predictions sử dụng BM25
    """
    tokenized_case = tokenize_text(case_text)
    bm25_scores = bm25_model.get_scores(tokenized_case)
    
    # Lấy indices của top K scores
    top_k_indices = np.argsort(bm25_scores)[-k:][::-1]
    predicted_ids = [law_ids[i] for i in top_k_indices]
    
    return predicted_ids

# --- CÁC HÀM ĐÁNH GIÁ GIỮ NGUYÊN ---
def calculate_metrics(predicted_ids, true_ids):
    predicted_set = set(predicted_ids)
    true_set = set(true_ids)
    if not true_set: return 0, 0, 0
    true_positives = len(predicted_set.intersection(true_set))
    precision = true_positives / len(predicted_set) if predicted_set else 0
    recall = true_positives / len(true_set) if true_set else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return precision, recall, f1

def calculate_average_precision(predicted_ids, true_ids):
    true_set = set(true_ids)
    if not true_set: return 0.0
    hits = 0
    sum_precisions = 0.0
    for i, p_id in enumerate(predicted_ids):
        if p_id in true_set:
            hits += 1
            precision_at_k = hits / (i + 1)
            sum_precisions += precision_at_k
    return sum_precisions / len(true_set) if hits > 0 else 0.0

def evaluate_model_bm25(cases_to_evaluate, ground_truth_dict, bm25_model, law_ids, k_values):
    """
    Đánh giá mô hình BM25
    """
    results_by_k = {k: {'precisions': [], 'recalls': [], 'f1s': [], 'aps': []} for k in k_values}
    
    for k in k_values:
        for case_id, case_text in cases_to_evaluate.items():
            true_ids = ground_truth_dict.get(case_id, [])
            if not true_ids: continue
            
            predicted_ids = get_top_k_predictions_bm25(case_text, bm25_model, law_ids, k)
            precision, recall, f1 = calculate_metrics(predicted_ids, true_ids)
            ap = calculate_average_precision(predicted_ids, true_ids)
            
            results_by_k[k]['precisions'].append(precision)
            results_by_k[k]['recalls'].append(recall)
            results_by_k[k]['f1s'].append(f1)
            results_by_k[k]['aps'].append(ap)
    
    final_metrics = {'k': [], 'avg_precision': [], 'avg_recall': [], 'avg_f1': [], 'map': []}
    for k, metrics in results_by_k.items():
        if metrics['precisions']:
            final_metrics['k'].append(k)
            final_metrics['avg_precision'].append(np.mean(metrics['precisions']))
            final_metrics['avg_recall'].append(np.mean(metrics['recalls']))
            final_metrics['avg_f1'].append(np.mean(metrics['f1s']))
            final_metrics['map'].append(np.mean(metrics['aps']))
    
    return final_metrics

# --- HÀM VẼ BIỂU ĐỒ GIỮ NGUYÊN ---
def plot_results(metrics):
    """
    Vẽ biểu đồ kết quả đánh giá một cách rõ ràng trên lưới 2x2.
    Hàm này đã được tùy chỉnh để hiển thị các mốc K thưa hơn, dễ đọc hơn.
    """
    if not metrics or not metrics['k']:
        print("Không có đủ dữ liệu để vẽ biểu đồ.")
        return

    k_values = metrics['k']
    
    # Tạo danh sách các mốc trên trục X để hiển thị
    max_k = k_values[-1]
    ticks_to_show = [5, 25] + list(range(50, max_k + 1, 25))
    if max_k not in ticks_to_show:
        ticks_to_show.append(max_k)
    ticks_to_show = sorted(list(set(ticks_to_show)))

    # Tạo một figure và một lưới 2x2 các subplots
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Kết Quả Đánh Giá Mô Hình BM25 theo Top K', fontsize=16)

    # 1. Biểu đồ Precision
    axs[0, 0].plot(k_values, metrics['avg_precision'], marker='o', linestyle='-', color='b', label='Avg. Precision')
    axs[0, 0].set_title('Average Precision vs. K')
    axs[0, 0].set_xlabel('Top K')
    axs[0, 0].set_ylabel('Precision')
    axs[0, 0].grid(True)
    axs[0, 0].legend()
    axs[0, 0].set_xticks(ticks_to_show)

    # 2. Biểu đồ Recall
    axs[0, 1].plot(k_values, metrics['avg_recall'], marker='s', linestyle='-', color='g', label='Avg. Recall')
    axs[0, 1].set_title('Average Recall vs. K')
    axs[0, 1].set_xlabel('Top K')
    axs[0, 1].set_ylabel('Recall')
    axs[0, 1].grid(True)
    axs[0, 1].legend()
    axs[0, 1].set_xticks(ticks_to_show)

    # 3. Biểu đồ F1-Score
    axs[1, 0].plot(k_values, metrics['avg_f1'], marker='^', linestyle='-', color='r', label='Avg. F1-Score')
    axs[1, 0].set_title('Average F1-Score vs. K')
    axs[1, 0].set_xlabel('Top K')
    axs[1, 0].set_ylabel('F1-Score')
    axs[1, 0].grid(True)
    axs[1, 0].legend()
    axs[1, 0].set_xticks(ticks_to_show)

    # 4. Biểu đồ MAP
    axs[1, 1].plot(k_values, metrics['map'], marker='d', linestyle='-', color='purple', label='MAP')
    axs[1, 1].set_title('Mean Average Precision (MAP) vs. K')
    axs[1, 1].set_xlabel('Top K')
    axs[1, 1].set_ylabel('MAP Score')
    axs[1, 1].grid(True)
    axs[1, 1].legend()
    axs[1, 1].set_xticks(ticks_to_show)

    # Tự động điều chỉnh layout cho đẹp
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

# --- Main Execution ---
if __name__ == "__main__":
    overall_start = time.time()
    print(f"[{datetime.now().strftime('%H:%M:%S')}] ===== BẮT ĐẦU CHƯƠNG TRÌNH =====")
    
    LAW_DB_FILE = 'laws_db.json'
    LABELED_DATA_FILE = 'labeled_data.csv'
    CASES_FILE = 'sample_case.json'

    print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading law data from new format...")
    law_corpus, law_tokenized_corpus, law_ids, law_lookup_dict = load_laws_from_new_format(LAW_DB_FILE)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Loaded {len(law_corpus)} law documents.")

    print(f"[{datetime.now().strftime('%H:%M:%S')}] Building BM25 model...")
    bm25_model = build_bm25_model(law_tokenized_corpus)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] BM25 model built successfully.")

    print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading labeled data for evaluation from CSV...")
    load_start = time.time()
    ground_truth_dict = load_ground_truth_from_csv(LABELED_DATA_FILE, law_lookup_dict)
    load_end = time.time()
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Hoàn thành load labeled data trong {load_end - load_start:.2f} giây")
    
    if not ground_truth_dict:
        print("No valid ground truth data loaded. Exiting.")
    else:
        case_ids_to_evaluate = list(ground_truth_dict.keys())
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading cases for evaluation...")
        cases_load_start = time.time()
        cases_to_evaluate = load_cases(CASES_FILE, case_ids_to_evaluate)
        cases_load_end = time.time()
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Loaded {len(cases_to_evaluate)} labeled cases in {cases_load_end - cases_load_start:.2f} giây")

        if cases_to_evaluate:
            k_values = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 135, 140, 145, 150, 155, 160, 165, 170, 175, 180, 185, 190, 195, 200]
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Evaluating BM25 model for K = {k_values}...")
            
            evaluation_results = evaluate_model_bm25(
                cases_to_evaluate, ground_truth_dict, bm25_model, 
                law_ids, k_values
            )

            print(f"\n[{datetime.now().strftime('%H:%M:%S')}] === BM25 EVALUATION RESULTS ===")
            print("{:<5} {:<15} {:<15} {:<15} {:<15}".format("K", "Avg Precision", "Avg Recall", "Avg F1-Score", "MAP"))
            for i in range(len(evaluation_results['k'])):
                print("{:<5} {:<15.4f} {:<15.4f} {:<15.4f} {:<15.4f}".format(
                    evaluation_results['k'][i],
                    evaluation_results['avg_precision'][i],
                    evaluation_results['avg_recall'][i],
                    evaluation_results['avg_f1'][i],
                    evaluation_results['map'][i]
                ))
            
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Bắt đầu vẽ biểu đồ...")
            plot_start = time.time()
            plot_results(evaluation_results)
            plot_end = time.time()
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Hoàn thành vẽ biểu đồ trong {plot_end - plot_start:.2f} giây")
        else:
            print("Could not find the case texts for the labeled data provided.")
    
    overall_end = time.time()
    total_time = overall_end - overall_start
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] ===== HOÀN THÀNH CHƯƠNG TRÌNH =====")
    print(f"Tổng thời gian thực hiện: {total_time/60:.2f} phút ({total_time:.2f} giây)")