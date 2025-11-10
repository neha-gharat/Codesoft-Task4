import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk  

ratings_data = {
    'User': ['A', 'A', 'A', 'B', 'B', 'C', 'C', 'D', 'D', 'E'],
    'Movie': ['Inception', 'Titanic', 'Avatar', 'Inception', 'The Matrix',
              'Titanic', 'The Dark Knight', 'Avatar', 'The Matrix', 'Inception'],
    'Rating': [5, 4, 4, 5, 3, 4, 5, 4, 4, 5]
}

ratings_df = pd.DataFrame(ratings_data)


user_movie_matrix = ratings_df.pivot_table(index='User', columns='Movie', values='Rating').fillna(0)


user_similarity = cosine_similarity(user_movie_matrix)
user_similarity_df = pd.DataFrame(user_similarity, index=user_movie_matrix.index, columns=user_movie_matrix.index)


def get_recommendations(user, num_recommendations=3):
    sim_scores = user_similarity_df[user]
    weighted_ratings = user_movie_matrix.T.dot(sim_scores) / sim_scores.sum()
    rated_movies = user_movie_matrix.loc[user][user_movie_matrix.loc[user] > 0].index
    recommendations = weighted_ratings.drop(rated_movies)
    return recommendations.sort_values(ascending=False).head(num_recommendations)


root = tk.Tk()
root.title("🎬 Movie Recommendation System")
root.geometry("520x420")


BACKGROUND_COLOR = "#101820"  
TEXT_COLOR = "#00BFFF"        
OUTPUT_BG_COLOR = "#182633"

try:
    bg_image = Image.open("background.png")  
    bg_image = bg_image.resize((520, 420), Image.LANCZOS)
    bg_photo = ImageTk.PhotoImage(bg_image)
    bg_label = tk.Label(root, image=bg_photo)
    bg_label.place(x=0, y=0, relwidth=1, relheight=1)
except Exception:
    root.configure(bg=BACKGROUND_COLOR)


title_label = tk.Label(root, text="🎬 Movie Recommendation System",
                       font=("Helvetica", 16, "bold"), bg=BACKGROUND_COLOR, fg=TEXT_COLOR)
title_label.pack(pady=15)

frame = tk.Frame(root, bg=BACKGROUND_COLOR)
frame.pack(pady=10)

# User Dropdown
user_label = tk.Label(frame, text="Select User:", font=("Helvetica", 12),
                      bg=BACKGROUND_COLOR, fg="white")
user_label.grid(row=0, column=0, padx=5)

user_var = tk.StringVar()
user_dropdown = ttk.Combobox(frame, textvariable=user_var, values=list(user_movie_matrix.index),
                             font=("Helvetica", 11))
user_dropdown.grid(row=0, column=1, padx=5)
user_dropdown.current(0)

# Function to show recommendations
def show_recommendations():
    user = user_var.get()
    recs = get_recommendations(user)

    # Clear previous results
    for widget in result_frame.winfo_children():
        widget.destroy()

    # Output header
    tk.Label(result_frame, text=f"🎥 Top Recommendations for User {user}:",
             font=("Helvetica", 13, "bold"), bg=OUTPUT_BG_COLOR, fg="#00FF99").pack(pady=5)

    # Movie recommendations
    for i, (movie, score) in enumerate(recs.items(), start=1):
        tk.Label(result_frame, text=f"{i}. {movie}  ⭐ (Predicted Rating: {round(score, 2)})",
                 font=("Helvetica", 11), bg=OUTPUT_BG_COLOR, fg="white").pack(anchor="w", padx=20)

# Get Recommendations button
recommend_button = tk.Button(root, text="Get Recommendations", command=show_recommendations,
                             font=("Helvetica", 12, "bold"), bg="#00BFFF", fg="white",
                             padx=10, pady=5, relief="flat")
recommend_button.pack(pady=15)

# Result area with colored background
result_frame = tk.Frame(root, bg=OUTPUT_BG_COLOR, bd=2, relief="ridge")
result_frame.pack(pady=10, padx=20, fill="both", expand=True)

# Exit button
exit_button = tk.Button(root, text="Exit", command=root.quit,
                        font=("Helvetica", 11, "bold"), bg="red", fg="white",
                        padx=10, pady=3, relief="flat")
exit_button.pack(pady=10)

root.mainloop()
