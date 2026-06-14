# Use a lightweight Python image
FROM python:3.12-slim

# Set the working directory inside the container
WORKDIR /app

# Copy the requirements file first (to leverage Docker caching)
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of your application code
# This includes app.py, templates, static, and your .joblib files
COPY . .

# Expose the port Flask/Gunicorn will run on
EXPOSE 5000

# The command to run the app using Gunicorn
# -w 4: starts 4 worker processes
# -b: binds it to 0.0.0.0 (external access) on port 8080
CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:5000", "app:app"]