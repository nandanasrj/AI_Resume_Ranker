import os
from datetime import datetime

from flask import Flask, render_template, request, redirect, url_for, send_file, flash
from werkzeug.utils import secure_filename
import pandas as pd

from resume_ranker import rank_resumes

UPLOAD_FOLDER = "uploads"
REPORT_FOLDER = "reports"
ALLOWED_EXTENSIONS = {"pdf"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["REPORT_FOLDER"] = REPORT_FOLDER
app.secret_key = "supersecretkey"

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        job_description = request.form.get("job_description", "").strip()
        files = request.files.getlist("resumes")

        if not job_description:
            flash("Please paste or type the job description.")
            return redirect(url_for("index"))

        resume_paths = []
        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
                file.save(save_path)
                resume_paths.append(save_path)

        if not resume_paths:
            flash("Please upload at least one PDF resume.")
            return redirect(url_for("index"))

        df_results = rank_resumes(resume_paths, job_description)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_name = f"resume_ranking_{timestamp}.csv"
        report_path = os.path.join(app.config["REPORT_FOLDER"], report_name)
        df_results.to_csv(report_path, index=False)

        return render_template(
            "results.html",
            tables=df_results.to_dict(orient="records"),
            report_name=report_name
        )

    return render_template("index.html")

@app.route("/download/<report_name>")
def download_report(report_name):
    report_path = os.path.join(app.config["REPORT_FOLDER"], report_name)
    if not os.path.exists(report_path):
        flash("Report not found.")
        return redirect(url_for("index"))
    return send_file(report_path, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
