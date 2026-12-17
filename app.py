import os
import pickle

import pandas as pd
from flask import Flask, Response, jsonify, request

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load the trained SVM once at start-up
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "svm.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Column order the model was trained with
FEATURES = [
    "Gender", "Married", "Dependents", "Education", "Self_Employed",
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
    "Loan_Amount_Term", "Credit_History", "Property_Area",
]

# Label encodings (alphabetical, as produced by sklearn's LabelEncoder)
GENDER = {"Female": 0, "Male": 1}
YES_NO = {"No": 0, "Yes": 1}
EDUCATION = {"Graduate": 0, "Not Graduate": 1}
PROPERTY = {"Rural": 0, "Semiurban": 1, "Urban": 2}


def parse_payload(data):
    """Validate the incoming JSON and convert it to model-ready numbers."""
    try:
        row = {
            "Gender": GENDER[data["Gender"]],
            "Married": YES_NO[data["Married"]],
            "Dependents": int(data["Dependents"]),
            "Education": EDUCATION[data["Education"]],
            "Self_Employed": YES_NO[data["Self_Employed"]],
            "ApplicantIncome": float(data["ApplicantIncome"]),
            "CoapplicantIncome": float(data["CoapplicantIncome"] or 0),
            "LoanAmount": float(data["LoanAmount"]),
            "Loan_Amount_Term": float(data["Loan_Amount_Term"]),
            "Credit_History": int(data["Credit_History"]),
            "Property_Area": PROPERTY[data["Property_Area"]],
        }
    except (KeyError, TypeError, ValueError):
        raise ValueError("Please fill in every field with valid values.")

    if row["Dependents"] not in (0, 1, 2, 3):
        raise ValueError("Dependents must be between 0 and 3+.")
    if row["Credit_History"] not in (0, 1):
        raise ValueError("Credit history must be Yes or No.")
    if row["ApplicantIncome"] <= 0 or row["LoanAmount"] <= 0 or row["Loan_Amount_Term"] <= 0:
        raise ValueError("Income, loan amount and term must be greater than zero.")
    if row["CoapplicantIncome"] < 0:
        raise ValueError("Co-applicant income cannot be negative.")
    return row


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return Response(PAGE, mimetype="text/html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        row = parse_payload(request.get_json(force=True, silent=True) or {})
    except ValueError as err:
        return jsonify(error=str(err)), 400

    X = pd.DataFrame([row], columns=FEATURES)
    label = str(model.predict(X)[0])
    margin = float(model.decision_function(X)[0])  # >0 leans to classes_[1] ("Y")

    approved = label == "Y"
    strength = abs(margin)
    if strength < 0.3:
        level = "Borderline"
    elif strength < 1.0:
        level = "Moderate"
    else:
        level = "Strong"

    return jsonify(approved=approved, margin=round(margin, 3), level=level)


@app.route("/health")
def health():
    return jsonify(status="ok")


# ---------------------------------------------------------------------------
# Front-end (single page, no template engine needed)
# ---------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan Eligibility Checker</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=DM+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root{
    --ink:#10223B; --ink-2:#1A3457; --paper:#F4F6F9; --card:#FFFFFF;
    --line:#DCE2EA; --text:#1B2635; --muted:#5E6B7C;
    --gold:#E3A72F; --ok:#0E8F7E; --ok-bg:#DDF3EE; --bad:#C8453B; --bad-bg:#FBE4E1;
    --radius:14px;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  html{scroll-behavior:smooth}
  body{font-family:'DM Sans',system-ui,sans-serif;color:var(--text);background:var(--paper);min-height:100vh}

  .shell{display:grid;grid-template-columns:minmax(320px,430px) 1fr;min-height:100vh}

  /* ---------- left rail ---------- */
  .rail{
    background:var(--ink);color:#EAF0F8;padding:48px 40px;
    position:sticky;top:0;height:100vh;display:flex;flex-direction:column;justify-content:space-between;
    background-image:
      radial-gradient(circle at 110% -10%, rgba(227,167,47,.22) 0 180px, transparent 181px),
      radial-gradient(circle at -20% 110%, rgba(255,255,255,.06) 0 220px, transparent 221px);
    overflow:hidden;
  }
  .brand{display:flex;align-items:center;gap:10px;font-weight:600;font-size:15px;color:#C9D6E8}
  .brand i{width:30px;height:30px;border-radius:8px;background:var(--gold);display:grid;place-items:center;color:var(--ink);font-style:normal;font-weight:800}
  h1{font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:clamp(34px,4vw,48px);line-height:1.04;letter-spacing:-.02em;margin-bottom:16px}
  .lede{color:#B5C4D9;line-height:1.55;max-width:34ch}
  .foot{font-size:12.5px;color:#8FA2BC;line-height:1.5;max-width:38ch}

  /* verdict */
  .verdict{margin-top:30px;border-radius:var(--radius);padding:22px;background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.14);display:none}
  .verdict.show{display:block;animation:pop .35s ease}
  @keyframes pop{from{transform:scale(.97);opacity:0}to{transform:none;opacity:1}}
  .verdict .tag{display:inline-block;font-size:12.5px;font-weight:600;padding:4px 10px;border-radius:99px;margin-bottom:12px}
  .verdict.yes .tag{background:var(--ok-bg);color:#07574d}
  .verdict.no  .tag{background:var(--bad-bg);color:#8d2b23}
  .verdict h2{font-family:'Bricolage Grotesque',sans-serif;font-size:30px;line-height:1.1;margin-bottom:8px}
  .verdict p{color:#B5C4D9;font-size:14.5px;line-height:1.5}
  .meter{margin-top:18px}
  .meter .bar{position:relative;height:8px;border-radius:99px;background:linear-gradient(90deg,var(--bad),#D9B341 50%,var(--ok))}
  .meter .pin{position:absolute;top:50%;width:18px;height:18px;border-radius:50%;background:#fff;border:3px solid var(--ink);transform:translate(-50%,-50%);transition:left .6s cubic-bezier(.2,.8,.2,1)}
  .meter .scale{display:flex;justify-content:space-between;font-size:12px;color:#8FA2BC;margin-top:8px}

  /* ---------- form ---------- */
  .main{padding:48px clamp(20px,5vw,64px);display:flex;justify-content:center}
  form{width:100%;max-width:760px}
  fieldset{border:0;background:var(--card);border:1px solid var(--line);border-radius:var(--radius);padding:26px 26px 8px;margin-bottom:20px}
  legend{float:left;width:100%;font-family:'Bricolage Grotesque',sans-serif;font-weight:700;font-size:20px;margin-bottom:4px}
  .hint{clear:both;color:var(--muted);font-size:14px;margin-bottom:18px}
  .grid{display:grid;grid-template-columns:1fr 1fr;gap:18px 20px;clear:both}
  .field{display:flex;flex-direction:column;margin-bottom:18px}
  label{font-size:14px;font-weight:600;margin-bottom:7px}
  label small{font-weight:400;color:var(--muted)}
  input,select{
    font:inherit;color:var(--text);background:#FBFCFD;border:1.5px solid var(--line);border-radius:10px;
    padding:12px 13px;width:100%;transition:border-color .15s, box-shadow .15s;
  }
  select{appearance:none;background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='12' height='8' viewBox='0 0 12 8'><path d='M1 1l5 5 5-5' fill='none' stroke='%235E6B7C' stroke-width='2' stroke-linecap='round'/></svg>");background-repeat:no-repeat;background-position:right 14px center;padding-right:36px}
  input:hover,select:hover{border-color:#BAC5D3}
  input:focus-visible,select:focus-visible,button:focus-visible{outline:3px solid rgba(227,167,47,.55);outline-offset:1px;border-color:var(--gold)}

  .seg{display:grid;grid-template-columns:1fr 1fr;gap:8px}
  .seg input{position:absolute;opacity:0;pointer-events:none}
  .seg label{margin:0;text-align:center;padding:12px;border:1.5px solid var(--line);border-radius:10px;background:#FBFCFD;cursor:pointer;font-weight:500;transition:all .15s}
  .seg input:checked + label{background:var(--ink);color:#fff;border-color:var(--ink)}
  .seg input:focus-visible + label{outline:3px solid rgba(227,167,47,.55);outline-offset:1px}

  .actions{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
  button{font:inherit;cursor:pointer}
  .primary{background:var(--gold);color:var(--ink);border:0;border-radius:12px;padding:15px 28px;font-weight:700;font-size:16px;transition:transform .12s, filter .15s}
  .primary:hover{filter:brightness(1.05)} .primary:active{transform:translateY(1px)}
  .primary[disabled]{opacity:.6;cursor:wait}
  .ghost{background:none;border:0;color:var(--muted);font-weight:600;padding:12px}
  .ghost:hover{color:var(--text)}
  .error{display:none;margin-top:14px;color:#8d2b23;background:var(--bad-bg);border-radius:10px;padding:12px 14px;font-size:14.5px}
  .error.show{display:block}

  @media (max-width:900px){
    .shell{grid-template-columns:1fr}
    .rail{position:static;height:auto;padding:32px 22px 36px;gap:28px}
    .foot{display:none}
    .main{padding:28px 16px 48px}
  }
  @media (max-width:560px){ .grid{grid-template-columns:1fr} fieldset{padding:22px 18px 6px} }
  @media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
</head>
<body>
<div class="shell">

  <aside class="rail" id="rail">
    <div>
      <div class="brand"><i>₹</i> LoanLens</div>
      <div style="margin-top:56px">
        <h1>Check your loan eligibility in seconds.</h1>
        <p class="lede">Fill in the applicant details and our SVM model will estimate whether the application is likely to be approved.</p>
      </div>

      <div class="verdict" id="verdict" role="status" aria-live="polite">
        <span class="tag" id="vTag"></span>
        <h2 id="vTitle"></h2>
        <p id="vText"></p>
        <div class="meter">
          <div class="bar"><div class="pin" id="pin" style="left:50%"></div></div>
          <div class="scale"><span>Rejected</span><span>Approved</span></div>
        </div>
      </div>
    </div>
    <p class="foot">This is a machine-learning estimate for demonstration purposes. It is not a financial decision or a guarantee of approval by any lender.</p>
  </aside>

  <main class="main">
    <form id="form" novalidate>

      <fieldset>
        <legend>About the applicant</legend>
        <p class="hint">Basic personal details.</p>
        <div class="grid">
          <div class="field">
            <label>Gender</label>
            <div class="seg">
              <input type="radio" name="Gender" id="g1" value="Male" checked><label for="g1">Male</label>
              <input type="radio" name="Gender" id="g2" value="Female"><label for="g2">Female</label>
            </div>
          </div>
          <div class="field">
            <label>Married</label>
            <div class="seg">
              <input type="radio" name="Married" id="m1" value="Yes" checked><label for="m1">Yes</label>
              <input type="radio" name="Married" id="m2" value="No"><label for="m2">No</label>
            </div>
          </div>
          <div class="field">
            <label for="Dependents">Dependents</label>
            <select id="Dependents" name="Dependents">
              <option value="0">0</option><option value="1">1</option><option value="2">2</option><option value="3">3 or more</option>
            </select>
          </div>
          <div class="field">
            <label for="Education">Education</label>
            <select id="Education" name="Education">
              <option>Graduate</option><option>Not Graduate</option>
            </select>
          </div>
          <div class="field">
            <label>Self employed</label>
            <div class="seg">
              <input type="radio" name="Self_Employed" id="s1" value="No" checked><label for="s1">No</label>
              <input type="radio" name="Self_Employed" id="s2" value="Yes"><label for="s2">Yes</label>
            </div>
          </div>
          <div class="field">
            <label for="Property_Area">Property area</label>
            <select id="Property_Area" name="Property_Area">
              <option>Urban</option><option>Semiurban</option><option>Rural</option>
            </select>
          </div>
        </div>
      </fieldset>

      <fieldset>
        <legend>Income</legend>
        <p class="hint">Monthly income in rupees.</p>
        <div class="grid">
          <div class="field">
            <label for="ApplicantIncome">Applicant income</label>
            <input type="number" id="ApplicantIncome" name="ApplicantIncome" min="1" step="any" placeholder="e.g. 5000" inputmode="decimal" required>
          </div>
          <div class="field">
            <label for="CoapplicantIncome">Co-applicant income <small>(0 if none)</small></label>
            <input type="number" id="CoapplicantIncome" name="CoapplicantIncome" min="0" step="any" value="0" inputmode="decimal">
          </div>
        </div>
      </fieldset>

      <fieldset>
        <legend>The loan</legend>
        <p class="hint">What is being requested, and the applicant's repayment record.</p>
        <div class="grid">
          <div class="field">
            <label for="LoanAmount">Loan amount <small>(in thousands)</small></label>
            <input type="number" id="LoanAmount" name="LoanAmount" min="1" step="any" placeholder="e.g. 128" inputmode="decimal" required>
          </div>
          <div class="field">
            <label for="Loan_Amount_Term">Loan term <small>(months)</small></label>
            <select id="Loan_Amount_Term" name="Loan_Amount_Term">
              <option>12</option><option>36</option><option>60</option><option>84</option>
              <option>120</option><option>180</option><option>240</option><option>300</option>
              <option selected>360</option><option>480</option>
            </select>
          </div>
          <div class="field" style="grid-column:1/-1">
            <label>Credit history meets guidelines?</label>
            <div class="seg">
              <input type="radio" name="Credit_History" id="c1" value="1" checked><label for="c1">Yes, good record</label>
              <input type="radio" name="Credit_History" id="c2" value="0"><label for="c2">No, issues on record</label>
            </div>
          </div>
        </div>
      </fieldset>

      <div class="actions">
        <button class="primary" type="submit" id="go">Check eligibility</button>
        <button class="ghost" type="button" id="reset">Reset</button>
      </div>
      <div class="error" id="err" role="alert"></div>
    </form>
  </main>
</div>

<script>
const form = document.getElementById('form');
const go = document.getElementById('go');
const err = document.getElementById('err');
const box = document.getElementById('verdict');

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  err.classList.remove('show');

  const payload = Object.fromEntries(new FormData(form).entries());
  if (!payload.ApplicantIncome || !payload.LoanAmount) {
    err.textContent = 'Please enter the applicant income and the loan amount.';
    err.classList.add('show');
    return;
  }

  go.disabled = true; go.textContent = 'Checking…';
  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Something went wrong.');
    showResult(data);
  } catch (ex) {
    err.textContent = ex.message;
    err.classList.add('show');
  } finally {
    go.disabled = false; go.textContent = 'Check eligibility';
  }
});

function showResult(d) {
  box.className = 'verdict show ' + (d.approved ? 'yes' : 'no');
  document.getElementById('vTag').textContent = d.level + ' signal';
  document.getElementById('vTitle').textContent = d.approved ? 'Likely to be approved' : 'Unlikely to be approved';
  document.getElementById('vText').textContent = d.approved
    ? 'Based on the details provided, this application looks similar to ones that were approved.'
    : 'Based on the details provided, this application looks similar to ones that were rejected.';
  // map decision margin (-2..2) onto the bar
  const pos = Math.max(4, Math.min(96, 50 + d.margin * 22));
  const pin = document.getElementById('pin');
  pin.style.left = '50%';
  requestAnimationFrame(() => requestAnimationFrame(() => pin.style.left = pos + '%'));
  if (window.innerWidth <= 900) box.scrollIntoView({behavior:'smooth', block:'center'});
}

document.getElementById('reset').addEventListener('click', () => {
  form.reset(); err.classList.remove('show'); box.className = 'verdict';
});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
