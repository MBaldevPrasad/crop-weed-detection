import os

dataset_path = "datasets/cottonweed"

print("=" * 50)
print("DATASET ANALYSIS")
print("=" * 50)

if not os.path.exists(dataset_path):
    print(f"ERROR: Dataset not found at {dataset_path}")
    print("Please check the path!")
else:
    classes = []
    total_images = 0
    
    for class_name in os.listdir(dataset_path):
        class_path = os.path.join(dataset_path, class_name)
        
        if os.path.isdir(class_path):
            # Count images in this class
            images = [f for f in os.listdir(class_path) 
                     if f.endswith(('.jpg', '.jpeg', '.png', '.JPG', '.PNG'))]
            
            image_count = len(images)
            total_images += image_count
            
            classes.append({
                'name': class_name,
                'count': image_count
            })
    
    # Sort by count
    classes.sort(key=lambda x: x['count'], reverse=True)
    
    print(f"\nTotal Classes: {len(classes)}")
    print(f"Total Images: {total_images}")
    print(f"Average Images per Class: {total_images / len(classes) if classes else 0:.1f}")
    print("\n" + "=" * 50)
    print("CLASS DISTRIBUTION:")
    print("=" * 50)
    
    for cls in classes:
        bar = "█" * int(cls['count'] / 10)  # Simple bar chart
        print(f"{cls['name']:20s} | {cls['count']:4d} images | {bar}")
    
    print("\n" + "=" * 50)
    
    # Check for imbalance
    if classes:
        min_count = min(c['count'] for c in classes)
        max_count = max(c['count'] for c in classes)
        imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
        
        print(f"\nImbalance Ratio: {imbalance_ratio:.2f}x")
        if imbalance_ratio > 3:
            print("⚠️  WARNING: Dataset is highly imbalanced!")
            print("   This can hurt accuracy. Consider data augmentation.")
        else:
            print("✅ Dataset balance is acceptable.")
