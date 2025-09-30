#!/usr/bin/env python3
import uuid
import base64
import json
import numpy as np
import time
import requests
from io import BytesIO
from PIL import Image
import matplotlib.pyplot as plt
from datetime import datetime
from openai import OpenAI

headers = {
    "Content-Type": "application/json",
    "Cache-Control": "no-cache",
    "X-Request-ID": str(uuid.uuid4())  # Unique request ID
}


def download_image_from_url(url, timeout=30):
    """Download image from URL using standard requests library."""
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()

        # Open image from response content
        img = Image.open(BytesIO(response.content))

        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')

        return img

    except Exception as e:
        print(f"Error downloading image from {url}: {e}")
        return None


def encode_image_from_url(url):
    """Download image from URL and convert to base64."""
    try:
        img = download_image_from_url(url)

        if img is None:
            print(f"Failed to download image from {url}")
            return None

        # Convert to base64
        buffer = BytesIO()
        img.save(buffer, format='JPEG')
        img_data = base64.b64encode(buffer.getvalue()).decode('utf-8')

        return f"data:image/jpeg;base64,{img_data}"

    except Exception as e:
        print(f"Error processing image {url}: {e}")
        return None


def describe_images_single(image_urls, focus_prompt=None, model_url="http://localhost:8000/v1/", model_name="gemma3-27b-it"):
    """Send multiple images to VLM for description with optional focus. For single model analysis only."""

    # Create focused prompt if provided
    if focus_prompt:
        prompt_text = f"""I am specifically looking for: "{focus_prompt}"

Analyze ALL images and provide a SINGLE comprehensive description focusing ONLY on "{focus_prompt}":

If "{focus_prompt}" is found, provide detailed analysis covering:

APPEARANCE & CHARACTERISTICS:
- Size, color, shape, and distinctive features
- Condition or state (new, old, damaged, etc.)
- Style or type variations if multiple instances

BEHAVIOR & MOVEMENT (if applicable):
- Speed and direction of movement
- Interaction with surroundings or other elements
- Purpose or pattern of behavior/movement

LOCATION & POSITIONING:
- Where it appears in the scene (foreground, background, center, etc.)
- Relationship to other elements if relevant
- Orientation or angle

QUANTITY & VARIATIONS:
- How many instances appear across images
- Differences between instances
- Grouping or individual appearances

CONTEXT & DETAILS:
- Any relevant contextual information about the "{focus_prompt}"
- Any changes across different images

If NOT found: Simply state "The specified feature '{focus_prompt}' is not present in any of the provided images."

IGNORE all unrelated background elements. Focus exclusively on the "{focus_prompt}" with rich descriptive detail.
Give me json output. Come up with your own keys for the json. Do not use keys like "description" or "summary"."""
    else:
        prompt_text = "Please describe what's happening across all these images. Provide a comprehensive description of the scenes, objects, people, and any activities you observe."

    # Prepare content array with text and images
    content = [{"type": "text", "text": prompt_text}]

    # Download and encode all images
    for i, url in enumerate(image_urls):
        print(f"Processing image {i+1}/{len(image_urls)}: {url}")

        base64_image = encode_image_from_url(url)

        if base64_image:
            content.append({
                "type": "image_url",
                "image_url": {"url": base64_image}
            })
        else:
            print(f"Skipping failed image: {url}")

    if len(content) == 1:  # Only text, no images loaded
        print("No images were successfully loaded.")
        return

    print(f"\nSending {len(content)-1} images to VLM at {model_url}...")

    # Create OpenAI client
    client = OpenAI(api_key="dummy", base_url=model_url)

    try:
        start_time = time.time()

        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": content
                }
            ],
            temperature=0.1,
            top_p=0.3,
            extra_headers=headers
        )

        end_time = time.time()
        processing_time = end_time - start_time

        description = response.choices[0].message.content

        print(f"\n⏱️  VLM processing time: {processing_time:.2f} seconds")
        print("\n" + "="*50)
        print("DESCRIPTION:")
        print("="*50)
        print(description)

        return {
            "description": description,
            "processing_time": processing_time,
            "model": model_name,
            "url": model_url
        }

    except Exception as e:
        print(f"Error calling API: {e}")
        return None


def call_vlm_model(image_urls, focus_prompt, model_name, base_url):
    """Call a specific VLM model with given parameters using OpenAI client."""

    # Create focused prompt if provided
    if focus_prompt:
        prompt_text = f"""I am specifically looking for: "{focus_prompt}"

Analyze ALL images and provide a SINGLE comprehensive description focusing ONLY on "{focus_prompt}":

If "{focus_prompt}" is found, provide detailed analysis covering:

APPEARANCE & CHARACTERISTICS:
- Size, color, shape, and distinctive features
- Condition or state (new, old, damaged, etc.)
- Style or type variations if multiple instances

BEHAVIOR & MOVEMENT (if applicable):
- Speed and direction of movement
- Interaction with surroundings or other elements
- Purpose or pattern of behavior/movement

LOCATION & POSITIONING:
- Where it appears in the scene (foreground, background, center, etc.)
- Relationship to other elements if relevant
- Orientation or angle

QUANTITY & VARIATIONS:
- How many instances appear across images
- Differences between instances
- Grouping or individual appearances

CONTEXT & DETAILS:
- Any relevant contextual information about the "{focus_prompt}"
- Any changes across different images

If NOT found: Simply state "The specified feature '{focus_prompt}' is not present in any of the provided images."

IGNORE all unrelated background elements. Focus exclusively on the "{focus_prompt}" with rich descriptive detail.
Give me json output. Come up with your own keys for the json. Do not use keys like "description" or "summary"."""
    else:
        prompt_text = "Please describe what's happening across all these images. Provide a comprehensive description of the scenes, objects, people, and any activities you observe."

    # Prepare content array with text and images
    content = [{"type": "text", "text": prompt_text}]

    # Download and encode all images
    for url in image_urls:
        base64_image = encode_image_from_url(url)
        if base64_image:
            content.append({
                "type": "image_url",
                "image_url": {"url": base64_image}
            })

    if len(content) == 1:
        return None, 0, "No images were successfully loaded"

    # Create OpenAI client with the specified base URL
    client = OpenAI(api_key="dummy", base_url=base_url)

    print(f"DEBUG: Calling {model_name} at {base_url}")
    print(f"DEBUG: Content length: {len(content)} items")
    print(f"DEBUG: Content types: {[item.get('type', 'unknown') for item in content]}")

    try:
        start_time = time.time()

        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": content
                }
            ],
            temperature=0.1,
            top_p=0.3,
            extra_headers=headers
        )

        end_time = time.time()
        processing_time = end_time - start_time

        description = response.choices[0].message.content

        return description, processing_time, None

    except Exception as e:
        return None, 0, str(e)


def compare_vlm_models(image_urls, focus_prompt, model_configs):
    """
    Compare responses from multiple VLM models.

    Args:
        image_urls (list): List of image URLs to process
        focus_prompt (str): Focus prompt for analysis
        model_configs (list): List of model configurations, each containing:
            - name: Display name for the model
            - model_name: API model name
            - base_url: API base URL
            - hardware: Hardware description (optional)
    """

    print(f"🔍 Comparing {len(model_configs)} VLM models on {len(image_urls)} images")
    print(f"Focus prompt: {focus_prompt}")
    print("=" * 70)

    results = {
        "timestamp": datetime.now().isoformat(),
        "image_urls": image_urls,
        "focus_prompt": focus_prompt,
        "models": {}
    }

    model_responses = {}

    # Test each model
    for i, config in enumerate(model_configs):
        model_key = config.get('name', f'model_{i}')
        print(f"\n🚀 Testing {model_key} ({config.get('hardware', 'Unknown hardware')})...")

        desc, time_taken, error = call_vlm_model(
            image_urls, focus_prompt, config['model_name'], config['base_url']
        )

        print(f"Result: {desc[:100]}..." if desc and len(desc) > 100 else f"Result: {desc}")

        results["models"][model_key] = {
            "response": desc,
            "processing_time": time_taken,
            "error": error,
            "hardware": config.get('hardware', 'Unknown'),
            "model_name": config['model_name'],
            "base_url": config['base_url']
        }

        model_responses[model_key] = desc

        if error:
            print(f"❌ {model_key} Error: {error}")
        else:
            print(f"✅ {model_key} completed in {time_taken:.2f}s")

    # Analysis
    analyze_responses(results, model_responses)

    # Save results to file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"vlm_comparison_{timestamp}.json"

    with open(filename, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n💾 Results saved to: {filename}")

    return results


def analyze_responses(results, model_responses):
    """Analyze and compare model responses."""

    print("\n" + "=" * 70)
    print("COMPARISON RESULTS")
    print("=" * 70)

    model_keys = list(model_responses.keys())

    if len(model_keys) < 2:
        print("Need at least 2 models for comparison")
        return

    # Calculate metrics for each model
    metrics = {}
    for model_key in model_keys:
        response = model_responses[model_key]
        if response:
            metrics[model_key] = calculate_response_metrics(response, results.get("focus_prompt", ""))
        else:
            metrics[model_key] = {
                "length": 0, "words": 0, "detail_coverage": 0,
                "quality_indicators": 0, "uncertainty_markers": 0,
                "prompt_relevance": 0, "quality_score": 0
            }

    # Display processing times
    print(f"\n⏱️  PROCESSING TIMES:")
    for model_key in model_keys:
        time_taken = results["models"][model_key]["processing_time"]
        hardware = results["models"][model_key].get("hardware", "Unknown")
        print(f"{model_key} ({hardware}): {time_taken:.2f}s")

    # Display response lengths
    print(f"\n📝 RESPONSE LENGTHS:")
    for model_key in model_keys:
        length = metrics[model_key]["length"]
        hardware = results["models"][model_key].get("hardware", "Unknown")
        print(f"{model_key} ({hardware}): {length} characters")

    # Content analysis
    print(f"\n🔍 CONTENT ANALYSIS:")

    focus_prompt = results.get("focus_prompt", "")
    if focus_prompt:
        print(f"\n🎯 FOCUS PROMPT ANALYSIS ('{focus_prompt}'):")
        for model_key in model_keys:
            response = model_responses[model_key]
            if response:
                mentions_focus = focus_prompt.lower() in response.lower()
                print(f"{model_key}: {'✅ Yes' if mentions_focus else '❌ No'}")

    # Quality metrics
    print(f"\n🏆 QUALITY SCORES:")
    for model_key in model_keys:
        score = metrics[model_key]["quality_score"]
        hardware = results["models"][model_key].get("hardware", "Unknown")
        print(f"{model_key} ({hardware}): {score} points")

    # Find best performing model
    best_model = max(model_keys, key=lambda k: metrics[k]["quality_score"])
    print(f"Winner: {best_model}")

    # Hardware efficiency analysis
    print(f"\n⚡ HARDWARE EFFICIENCY:")
    for model_key in model_keys:
        time_taken = results["models"][model_key]["processing_time"]
        if time_taken > 0:
            tokens_per_sec = metrics[model_key]["words"] / time_taken
            quality_per_sec = metrics[model_key]["quality_score"] / time_taken
            print(f"{model_key}: {tokens_per_sec:.1f} words/sec, {quality_per_sec:.2f} quality/sec")

    # Store analysis in results
    results["analysis"] = {
        "metrics": metrics,
        "winner": best_model,
        "focus_prompt": focus_prompt
    }

    # Display individual responses
    for model_key in model_keys:
        response = model_responses[model_key]
        hardware = results["models"][model_key].get("hardware", "Unknown")
        print(f"\n🤖 {model_key.upper()} ({hardware}) RESPONSE:")
        print("-" * 40)
        print(response if response else "No response")


def calculate_response_metrics(response, focus_prompt=""):
    """Calculate various metrics for a model response."""

    if not response:
        return {
            "length": 0, "words": 0, "detail_coverage": 0,
            "quality_indicators": 0, "uncertainty_markers": 0,
            "prompt_relevance": 0, "quality_score": 0
        }

    # Basic metrics
    length = len(response)
    words = len(response.split())

    # Detail coverage analysis
    detail_keywords = ['appearance', 'characteristics', 'behavior', 'movement', 'location',
                      'positioning', 'context', 'color', 'size', 'shape']
    detail_coverage = sum(1 for keyword in detail_keywords if keyword.lower() in response.lower())

    # Quality indicators
    quality_terms = ['detailed', 'specific', 'clearly', 'precisely', 'accurately',
                    'visible', 'evident', 'appears', 'shows', 'demonstrates']
    quality_indicators = sum(1 for term in quality_terms if term in response.lower())

    # Uncertainty markers
    uncertainty_terms = ['might', 'maybe', 'possibly', 'unclear', 'difficult to determine',
                        'not sure', 'appears to be']
    uncertainty_markers = sum(1 for term in uncertainty_terms if term in response.lower())

    # Prompt relevance
    prompt_relevance = 0
    if focus_prompt:
        prompt_keywords = focus_prompt.lower().split()
        prompt_relevance = sum(1 for word in prompt_keywords if word in response.lower())

    # Overall quality score
    quality_score = (detail_coverage * 2) + quality_indicators - uncertainty_markers + prompt_relevance

    return {
        "length": length,
        "words": words,
        "detail_coverage": detail_coverage,
        "quality_indicators": quality_indicators,
        "uncertainty_markers": uncertainty_markers,
        "prompt_relevance": prompt_relevance,
        "quality_score": quality_score
    }


def visualize_comparison_results(results_file=None, results_data=None):
    """Create visualizations comparing the models' performance."""

    if results_file:
        with open(results_file, 'r') as f:
            data = json.load(f)
    elif results_data:
        data = results_data
    else:
        print("Error: Either results_file or results_data must be provided")
        return

    # Extract data for visualization
    models = data["models"]
    model_names = list(models.keys())

    # Handle single model case
    if len(model_names) == 1:
        return visualize_single_model_results(data)
    elif len(model_names) < 2:
        print("No models to visualize")
        return

    # Processing times
    times = [models[model]["processing_time"] for model in model_names]

    # Response lengths (characters)
    response_lengths = []
    for model in model_names:
        response = models[model]["response"]
        length = len(response) if response else 0
        response_lengths.append(length)

    # Word counts
    word_counts = []
    for model in model_names:
        response = models[model]["response"]
        words = len(response.split()) if response else 0
        word_counts.append(words)

    # Extract quality scores if available
    quality_scores = []
    if "analysis" in data and "metrics" in data["analysis"]:
        for model in model_names:
            score = data["analysis"]["metrics"][model]["quality_score"]
            quality_scores.append(score)
    else:
        # Calculate on the fly
        for model in model_names:
            response = models[model]["response"]
            metrics = calculate_response_metrics(response, data.get("focus_prompt", ""))
            quality_scores.append(metrics["quality_score"])

    # Create visualization
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

    # Processing time comparison
    colors = plt.cm.Set3(np.linspace(0, 1, len(model_names)))
    bars1 = ax1.bar(model_names, times, color=colors)
    ax1.set_ylabel('Processing Time (seconds)')
    ax1.set_title('Processing Time Comparison')
    ax1.set_ylim(0, max(times) * 1.1 if times else 1)

    # Add value labels on bars
    for bar, time_val in zip(bars1, times):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{time_val:.2f}s', ha='center', va='bottom')

    # Response length comparison
    bars2 = ax2.bar(model_names, response_lengths, color=colors)
    ax2.set_ylabel('Response Length (characters)')
    ax2.set_title('Response Length Comparison')
    ax2.set_ylim(0, max(response_lengths) * 1.1 if response_lengths else 1)

    # Add value labels on bars
    for bar, length in zip(bars2, response_lengths):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{length}', ha='center', va='bottom')

    # Word count comparison
    bars3 = ax3.bar(model_names, word_counts, color=colors)
    ax3.set_ylabel('Word Count')
    ax3.set_title('Word Count Comparison')
    ax3.set_ylim(0, max(word_counts) * 1.1 if word_counts else 1)

    # Add value labels on bars
    for bar, words in zip(bars3, word_counts):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{words}', ha='center', va='bottom')

    # Quality score comparison
    bars4 = ax4.bar(model_names, quality_scores, color=colors)
    ax4.set_ylabel('Quality Score')
    ax4.set_title('Quality Score Comparison')
    ax4.set_ylim(0, max(quality_scores) * 1.1 if quality_scores else 1)

    # Add value labels on bars
    for bar, score in zip(bars4, quality_scores):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{score}', ha='center', va='bottom')

    # Add hardware labels
    for i, model in enumerate(model_names):
        hardware = models[model].get("hardware", "Unknown")
        for ax in [ax1, ax2, ax3, ax4]:
            ax.text(i, -max([max(times), max(response_lengths), max(word_counts), max(quality_scores)]) * 0.05,
                   hardware, ha='center', va='top', fontsize=8, style='italic')

    # Add comprehensive scoring explanation as a text box
    scoring_explanation = """Quality Score Components:
• Detail Coverage (×2): appearance, characteristics, behavior, movement, location, positioning, context, color, size, shape
• Quality Indicators (+1 each): detailed, specific, clearly, precisely, accurately, visible, evident, appears, shows, demonstrates
• Uncertainty Markers (-1 each): might, maybe, possibly, unclear, difficult to determine, not sure, appears to be
• Prompt Relevance (+1 each): mentions focus prompt keywords

Formula: (Detail Categories × 2) + Quality Terms - Uncertainty Terms + Prompt Keywords"""

    # Add explanation text box to the figure
    fig.text(0.02, 0.02, scoring_explanation, fontsize=8,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8),
             verticalalignment='bottom', horizontalalignment='left')

    plt.tight_layout(rect=[0, 0.15, 1, 1])  # Adjust layout to make room for text

    # Save visualization
    plot_filename = "vlm_comparison_latest.png"
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"📊 Comparison charts saved to: {plot_filename}")

    plt.show()

    return plot_filename


def visualize_single_model_results(data):
    """Create a simple visualization for single model results."""

    model_name = list(data["models"].keys())[0]
    model_data = data["models"][model_name]

    if not model_data["response"]:
        print("No response to visualize")
        return

    # Calculate metrics
    metrics = calculate_response_metrics(model_data["response"], data.get("focus_prompt", ""))

    # Create a simple summary chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Basic metrics
    basic_metrics = ['Processing Time (s)', 'Word Count', 'Characters', 'Quality Score']
    basic_values = [
        model_data["processing_time"],
        metrics["words"],
        metrics["length"],
        metrics["quality_score"]
    ]

    ax1.bar(basic_metrics, basic_values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
    ax1.set_title(f'{model_name} - Basic Metrics')
    ax1.tick_params(axis='x', rotation=45)

    # Add value labels
    for i, (metric, value) in enumerate(zip(basic_metrics, basic_values)):
        ax1.text(i, value + max(basic_values) * 0.01, f'{value:.1f}',
                ha='center', va='bottom')

    # Quality breakdown
    quality_components = ['Detail Coverage', 'Quality Terms', 'Uncertainty', 'Prompt Relevance']
    quality_values = [
        metrics["detail_coverage"] * 2,  # weighted
        metrics["quality_indicators"],
        -metrics["uncertainty_markers"],  # negative
        metrics["prompt_relevance"]
    ]

    colors = ['green' if v >= 0 else 'red' for v in quality_values]
    bars = ax2.bar(quality_components, quality_values, color=colors, alpha=0.7)
    ax2.set_title(f'{model_name} - Quality Score Breakdown')
    ax2.tick_params(axis='x', rotation=45)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)

    # Add value labels
    for bar, value in zip(bars, quality_values):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.,
                height + (0.5 if height >= 0 else -0.5),
                f'{value}', ha='center', va='bottom' if height >= 0 else 'top')

    plt.tight_layout()

    # Save visualization
    plot_filename = f"vlm_single_{model_name}_latest.png"
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"📊 Single model chart saved to: {plot_filename}")

    plt.show()

    # Print summary
    print(f"\n📈 SINGLE MODEL SUMMARY for {model_name}:")
    print(f"Processing Time: {model_data['processing_time']:.2f}s")
    print(f"Response Length: {metrics['length']} characters, {metrics['words']} words")
    print(f"Quality Score: {metrics['quality_score']} points")
    print(f"Hardware: {model_data.get('hardware', 'Unknown')}")

    return plot_filename


def benchmark_vlm(image_urls, focus_prompt, model_configs=None, single_model_config=None):
    """
    Main benchmarking function that handles both single and multi-model scenarios.

    Args:
        image_urls (list): List of image URLs to process
        focus_prompt (str): Focus prompt for analysis
        model_configs (list, optional): List of model configurations for comparison
        single_model_config (dict, optional): Single model configuration
    """

    if model_configs and len(model_configs) >= 2:
        # Multi-model comparison mode
        print("🔍 BENCHMARKING MODE: Multi-model comparison")
        results = compare_vlm_models(image_urls, focus_prompt, model_configs)

        if results:
            print("\n📊 Generating comparison visualizations...")
            visualize_comparison_results(results_data=results)

        return results

    elif single_model_config:
        # Single model mode
        print("🔍 BENCHMARKING MODE: Single model analysis")
        result = describe_images_single(
            image_urls,
            focus_prompt,
            single_model_config.get('base_url', 'http://localhost:8000/v1/'),
            single_model_config.get('model_name', 'gemma3-27b-it')
        )

        if result:
            # Create results structure for visualization
            results_data = {
                "timestamp": datetime.now().isoformat(),
                "image_urls": image_urls,
                "focus_prompt": focus_prompt,
                "models": {
                    single_model_config.get('name', 'single_model'): {
                        "response": result["description"],
                        "processing_time": result["processing_time"],
                        "error": None,
                        "hardware": single_model_config.get('hardware', 'Unknown'),
                        "model_name": result["model"],
                        "base_url": result["url"]
                    }
                }
            }

            print("\n📊 Generating single model visualization...")
            visualize_single_model_results(results_data)

            return results_data
    else:
        print("❌ Error: Please provide either model_configs (for comparison) or single_model_config (for single model)")
        return None


if __name__ == "__main__":
    # Example usage - replace with your image URLs and model configurations
    image_urls = [
        "https://picsum.photos/800/600?random=1",
        "https://picsum.photos/800/600?random=2",
        "https://picsum.photos/800/600?random=3",
        "https://picsum.photos/800/600?random=4",
        "https://picsum.photos/800/600?random=5"
    ]

    focus_prompt = "walking person"

    # BENCHMARKING EXAMPLES

    # Example 1: Multi-model comparison (PRIMARY USE CASE)
    print("=== VLM BENCHMARKING: MULTI-MODEL COMPARISON ===")
    model_configs = [
        {
            "name": "gemma_27b_h100",
            "model_name": "gemma3-27b-it",
            "base_url": "http://162.243.231.235:8000/v1/",
            "hardware": "H100"
        },
        {
            "name": "gemma_27b_amd",
            "model_name": "google/gemma-3-27b-it",
            "base_url": "http://129.212.176.156:8000/v1/",
            "hardware": "AMD"
        }
    ]

    # Run benchmark comparison
    benchmark_results = benchmark_vlm(
        image_urls=image_urls,
        focus_prompt=focus_prompt,
        model_configs=model_configs
    )

    print("\n✅ Multi-model benchmarking complete! Check generated visualization files.")

    # OPTIONAL: Uncomment below for single model testing
    # Example 2: Single model analysis (OPTIONAL - uncomment to use)
    """
    print("\n=== VLM BENCHMARKING: SINGLE MODEL ANALYSIS ===")
    single_model_config = {
        "name": "gemma_27b_test",
        "model_name": "gemma3-27b-it",
        "base_url": "http://localhost:8000/v1/",
        "hardware": "Local GPU"
    }

    # Run single model benchmark
    single_results = benchmark_vlm(
        image_urls=image_urls,
        focus_prompt=focus_prompt,
        single_model_config=single_model_config
    )

    print("\n✅ Single model benchmarking complete!")
    """