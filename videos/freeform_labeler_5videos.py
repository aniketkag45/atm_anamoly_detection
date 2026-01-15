# labeling_tool_continue.py
import cv2
import pandas as pd
import os

class ATMVideoLabeler:
    def __init__(self, videos_dir, clip_duration=4):
        self.videos_dir = videos_dir
        self.clip_duration = clip_duration
        self.labels_df = pd.DataFrame(columns=['video_path', 'clip_start', 'clip_end', 'activity', 'clip_id'])
        self.activity_classes = set()
        
        # Load existing labels if they exist
        self.load_existing_labels()
    
    def load_existing_labels(self):
        """Load existing labels from previous runs"""
        labels_file = "/home/mitsdu/atm_experiment/annotations/final_labels.csv"
        if os.path.exists(labels_file):
            self.labels_df = pd.read_csv(labels_file)
            self.activity_classes = set(self.labels_df['activity'].unique())
            print(f"📖 Loaded {len(self.labels_df)} existing labels")
            print(f"📖 Existing activities: {list(self.activity_classes)}")
        else:
            print("📝 Starting fresh - no existing labels found")
    
    def get_video_list(self):
        """Get list of videos, marking which are already labeled"""
        video_files = [f for f in os.listdir(self.videos_dir) if f.endswith(('.mp4', '.avi', '.mov'))]
        labeled_videos = set(self.labels_df['video_path'].apply(lambda x: os.path.basename(x)))
        
        videos_info = []
        for video_file in sorted(video_files):
            is_labeled = video_file in labeled_videos
            status = "✅ Labeled" if is_labeled else "📝 To Label"
            videos_info.append((video_file, is_labeled, status))
        
        return videos_info
    
    def is_video_fully_labeled(self, video_file):
        """Check if a video is already fully labeled"""
        video_path = os.path.join(self.videos_dir, video_file)
        labeled_clips = self.labels_df[self.labels_df['video_path'] == video_path]
        
        if labeled_clips.empty:
            return False
        
        # Check if we have the video info to compare
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return True  # Assume labeled if can't open
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        
        # If we have at least some labels, consider it labeled for now
        return len(labeled_clips) > 0
    
    def select_videos_to_label(self):
        """Let user select which videos to label"""
        videos_info = self.get_video_list()
        
        print("\n🎥 Available videos:")
        for i, (video_file, is_labeled, status) in enumerate(videos_info):
            print(f"{i+1}. {status}: {video_file}")
        
        print("\nChoose videos to label:")
        print("• Enter numbers (e.g., '2 3 5')")
        print("• 'all' for all unlabeled videos") 
        print("• 'redo' to re-label already labeled videos")
        print("• 'quit' to exit")
        
        choice = input("Your choice: ").strip().lower()
        
        if choice == 'quit':
            return []
        elif choice == 'all':
            return [v[0] for v in videos_info if not v[1]]
        elif choice == 'redo':
            return [v[0] for v in videos_info]
        else:
            try:
                indices = [int(x)-1 for x in choice.split()]
                return [videos_info[i][0] for i in indices if i < len(videos_info)]
            except:
                print("❌ Invalid choice. Labeling all unlabeled videos.")
                return [v[0] for v in videos_info if not v[1]]
    
    def label_video(self, video_file):
        """Label a single video"""
        video_path = os.path.join(self.videos_dir, video_file)
        
        # Check if video already has labels
        existing_labels = self.labels_df[self.labels_df['video_path'] == video_path]
        if not existing_labels.empty:
            print(f"📋 Video already has {len(existing_labels)} labels")
            response = input("Re-label this video? (y/n): ").lower()
            if response != 'y':
                print("Skipping video...")
                return
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Error opening: {video_file}")
            return
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames_per_clip = int(fps * self.clip_duration)
        
        print(f"\n🎥 Labeling: {video_file}")
        print(f"📊 FPS: {fps}, Total frames: {total_frames}")
        
        clip_id = 0
        total_clips = (total_frames + frames_per_clip - 1) // frames_per_clip
        
        # Remove existing labels for this video if re-labeling
        self.labels_df = self.labels_df[self.labels_df['video_path'] != video_path]
        
        for start_frame in range(0, total_frames, frames_per_clip):
            end_frame = min(start_frame + frames_per_clip, total_frames)
            
            # Play the clip
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            print(f"\n📹 Clip {clip_id+1}/{total_clips} (Frames {start_frame}-{end_frame})")
            print("⏯️  Playing... Press 'q' to stop and label")
            
            current_frame = start_frame
            while current_frame < end_frame:
                ret, frame = cap.read()
                if not ret:
                    break
                cv2.putText(frame, f"Clip {clip_id+1} - Press Q", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow('ATM Labeling - Press Q to Label', frame)
                if cv2.waitKey(25) & 0xFF == ord('q'):
                    break
                current_frame += 1
            
            cv2.destroyAllWindows()
            
            # Get activity label
            print("📝 What activity is happening?")
            if self.activity_classes:
                print("📚 Existing activities:", list(self.activity_classes))
            activity = input("Activity: ").strip()
            
            if activity.lower() == 'quit':
                break
            elif activity.lower() == 'skip':
                clip_id += 1
                continue
            elif activity.lower() == 'back' and clip_id > 0:
                clip_id -= 1
                continue
            elif activity:
                # Save the label
                new_label = pd.DataFrame([{
                    'video_path': video_path,
                    'clip_start': start_frame,
                    'clip_end': end_frame,
                    'activity': activity,
                    'clip_id': f"{video_file}_clip{clip_id:04d}"
                }])
                self.labels_df = pd.concat([self.labels_df, new_label], ignore_index=True)
                self.activity_classes.add(activity)
                print(f"✅ Saved as: {activity}")
                clip_id += 1
        
        cap.release()
        cv2.destroyAllWindows()
    
    def save_labels(self):
        """Save all labels"""
        output_path = "/home/mitsdu/atm_experiment/annotations/final_labels.csv"
        self.labels_df.to_csv(output_path, index=False)
        
        # Save classes
        classes_path = output_path.replace('.csv', '_classes.txt')
        with open(classes_path, 'w') as f:
            for i, cls in enumerate(sorted(self.activity_classes)):
                f.write(f"{i}: {cls}\n")
        
        print(f"💾 Saved {len(self.labels_df)} total labels to {output_path}")
        print(f"💾 {len(self.activity_classes)} unique activities")
        
        # Show summary
        print("\n📊 Labeling Summary:")
        video_count = self.labels_df['video_path'].nunique()
        print(f"• Videos labeled: {video_count}")
        print(f"• Total clips: {len(self.labels_df)}")
        print(f"• Activities: {list(self.activity_classes)}")

# Run the labeling
if __name__ == "__main__":
    labeler = ATMVideoLabeler("/home/mitsdu/atm_experiment/videos")
    
    while True:
        videos_to_label = labeler.select_videos_to_label()
        
        if not videos_to_label:
            print("No videos selected. Exiting.")
            break
        
        for video_file in videos_to_label:
            labeler.label_video(video_file)
            labeler.save_labels()
        
        another = input("\nLabel more videos? (y/n): ").lower()
        if another != 'y':
            break
    
    print("\n🎉 Labeling session completed!")
