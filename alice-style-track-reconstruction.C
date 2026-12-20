

#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>

#include "TCanvas.h"
#include "TGraph.h"
#include "TGraphErrors.h"
#include "TH1D.h"
#include "TF1.h"
#include "TLegend.h"
#include "TMatrixD.h"
#include "TVectorD.h"
#include "TDecompSVD.h"
#include "TRandom3.h"
#include "TStyle.h"

using namespace std;

// Hit resolution (m). Used for the Kalman R, the plot error bars and the toy MC.
const double kSigma = 0.01;

// Process noise (illustrative). Set to zero for a pure-statistics pull check.
const double kQ[3] = {1e-6, 1e-5, 1e-5};


// --------------------------------------------------
// Read measured detector hits from the Day 1 CSV
// --------------------------------------------------

bool readHits(const char* filename, vector<double>& x, vector<double>& y) {
    ifstream file(filename);

    if (!file.is_open()) {
        cerr << "Could not open " << filename << endl;
        return false;
    }

    string line;
    getline(file, line);  // skip CSV header

    while (getline(file, line)) {
        stringstream ss(line);
        string field;
        vector<string> fields;

        while (getline(ss, field, ',')) {
            fields.push_back(field);
        }

        if (fields.size() < 6) continue;

        // CSV columns:
        // 0 hit, 1 x_true, 2 y_true, 3 z_true, 4 x_measured, 5 y_measured
        x.push_back(stod(fields[4]));
        y.push_back(stod(fields[5]));
    }

    file.close();
    return !x.empty();
}


// --------------------------------------------------
// Circle fit (algebraic / Kasa least squares)
// x^2 + y^2 + D x + E y + F = 0
// --------------------------------------------------

bool fitCircle(const vector<double>& x, const vector<double>& y,
               double& xc, double& yc, double& radius) {
    int n = x.size();

    TMatrixD A(n, 3);
    TVectorD b(n);

    for (int i = 0; i < n; i++) {
        A(i, 0) = x[i];
        A(i, 1) = y[i];
        A(i, 2) = 1.0;
        b(i) = -(x[i] * x[i] + y[i] * y[i]);
    }

    TDecompSVD svd(A);
    Bool_t ok = false;
    TVectorD coeff = svd.Solve(b, ok);

    if (!ok) {
        cerr << "Circle fit failed." << endl;
        xc = yc = radius = 0;
        return false;
    }

    xc = -coeff(0) / 2.0;
    yc = -coeff(1) / 2.0;
    radius = sqrt(xc * xc + yc * yc - coeff(2));
    return true;
}

// y on the branch of the circle the track lives on (sgn = +1 upper, -1 lower).
// Returns false if x is outside the circle.
bool circleY(double x, double xc, double yc, double r, double sgn, double& yOut) {
    double d = r * r - (x - xc) * (x - xc);
    if (d < 0) return false;
    yOut = yc + sgn * sqrt(d);
    return true;
}


// --------------------------------------------------
// Simple 3-state Kalman filter
//
// State = [y, slope, curvature] at the current hit
// (local quadratic approximation of y(x); not a full helix filter).
//
// The seed is an exact quadratic through the first three hits.
// Its covariance is propagated from the hit noise, so it keeps the
// (strong) correlations between y, slope and curvature.
// --------------------------------------------------

struct KFResult {
    vector<double> predY;   // prediction before the update (= measurement for seed hits)
    vector<double> filtY;   // state after the update       (= measurement for seed hits)
    vector<double> innov;   // measurement - prediction     (0 for seed hits)
    vector<double> S;       // innovation variance          (0 for seed hits)
    vector<double> pull;    // innov / sqrt(S)              (0 for seed hits)
    double chi2 = 0.0;      // sum of innov^2 / S over the updated hits
    int    ndf  = 0;
    bool   ok   = false;
};

KFResult kalmanFilter(const vector<double>& x, const vector<double>& y,
                      double sigma, const double* Q) {
    const int n = x.size();
    KFResult res;

    if (n < 4) {
        cerr << "At least four hits are needed." << endl;
        return res;
    }

    const double R = sigma * sigma;

    res.predY.assign(n, 0.0);
    res.filtY.assign(n, 0.0);
    res.innov.assign(n, 0.0);
    res.S.assign(n, 0.0);
    res.pull.assign(n, 0.0);

    // ----------------------------------------------
    // Step 1: seed from first three hits.
    // Local coordinate u = x - x[2], y = a + b*u + c*u^2
    // State at hit 2 is (a, b, 2c).
    // ----------------------------------------------

    TMatrixD A(3, 3);
    TVectorD yv(3);

    for (int i = 0; i < 3; i++) {
        double u = x[i] - x[2];
        A(i, 0) = 1.0;
        A(i, 1) = u;
        A(i, 2) = u * u;
        yv(i) = y[i];
    }

    TMatrixD Ainv(A);
    double det = 0.0;
    Ainv.Invert(&det);

    if (fabs(det) < 1e-12) {
        cerr << "Seed fit failed (singular matrix)." << endl;
        return res;
    }

    TVectorD co = Ainv * yv;

    double state[3] = {co(0), co(1), 2.0 * co(2)};

    // Covariance of the coefficients: sigma^2 * Ainv * Ainv^T,
    // then transform (a, b, c) -> (a, b, 2c).
    TMatrixD C(Ainv, TMatrixD::kMultTranspose, Ainv);
    const double D[3] = {1.0, 1.0, 2.0};

    double P[3][3];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            P[r][c] = D[r] * D[c] * C(r, c) * R;
        }
    }

    for (int i = 0; i < 3; i++) {
        res.predY[i] = y[i];
        res.filtY[i] = y[i];
    }

    // ----------------------------------------------
    // Step 2: process the remaining hits
    // ----------------------------------------------

    for (int i = 3; i < n; i++) {

        double dx = x[i] - x[i - 1];

        double F[3][3] = {
            {1.0, dx,  0.5 * dx * dx},
            {0.0, 1.0, dx},
            {0.0, 0.0, 1.0}
        };

        // Predict state
        double newState[3] = {0.0, 0.0, 0.0};
        for (int r = 0; r < 3; r++)
            for (int k = 0; k < 3; k++)
                newState[r] += F[r][k] * state[k];
        for (int j = 0; j < 3; j++) state[j] = newState[j];

        // Predict covariance: Ppred = F P F^T + Q
        double FP[3][3] = {};
        double Ppred[3][3] = {};

        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                for (int k = 0; k < 3; k++)
                    FP[r][c] += F[r][k] * P[k][c];

        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                for (int k = 0; k < 3; k++)
                    Ppred[r][c] += FP[r][k] * F[c][k];

        for (int j = 0; j < 3; j++) Ppred[j][j] += Q[j];

        // Innovation and its variance
        double yPred = state[0];
        double innovation = y[i] - yPred;
        double S = Ppred[0][0] + R;

        // Kalman gain
        double K[3];
        for (int j = 0; j < 3; j++) K[j] = Ppred[j][0] / S;

        // Update state
        for (int j = 0; j < 3; j++) state[j] += K[j] * innovation;

        // Joseph covariance update: P = M Ppred M^T + K R K^T,  M = I - K H
        double M[3][3] = {
            {1.0 - K[0], 0.0, 0.0},
            {-K[1],      1.0, 0.0},
            {-K[2],      0.0, 1.0}
        };

        double MP[3][3] = {};
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                for (int k = 0; k < 3; k++)
                    MP[r][c] += M[r][k] * Ppred[k][c];

        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                double v = 0.0;
                for (int k = 0; k < 3; k++) v += MP[r][k] * M[c][k];
                P[r][c] = v + K[r] * R * K[c];
            }
        }

        res.predY[i] = yPred;
        res.filtY[i] = state[0];
        res.innov[i] = innovation;
        res.S[i]     = S;
        res.pull[i]  = innovation / sqrt(S);
        res.chi2    += innovation * innovation / S;
        res.ndf++;
    }

    res.ok = true;
    return res;
}


// --------------------------------------------------
// Main ROOT macro
// --------------------------------------------------

void day2_tracking(const char* filename = "day1_hits.csv") {
    gStyle->SetOptStat(1110);

    vector<double> x, y;

    if (!readHits(filename, x, y)) return;

    const int n = x.size();
    cout << "Number of detector hits: " << n << endl;

    // ----------------------------------------------
    // Circle fit
    // ----------------------------------------------

    double xc, yc, radius;
    if (!fitCircle(x, y, xc, yc, radius)) return;

    // Which branch of the circle is the track on?
    double yMean = 0.0;
    for (int i = 0; i < n; i++) yMean += y[i] / n;
    const double branch = (yMean >= yc) ? 1.0 : -1.0;

    // Radial residual chi2 of the circle fit (3 fitted parameters)
    double chi2Circle = 0.0;
    for (int i = 0; i < n; i++) {
        double d = sqrt((x[i] - xc) * (x[i] - xc) + (y[i] - yc) * (y[i] - yc)) - radius;
        chi2Circle += d * d / (kSigma * kSigma);
    }

    cout << "\nCircle fit results" << endl;
    cout << "Centre x: " << xc << " m" << endl;
    cout << "Centre y: " << yc << " m" << endl;
    cout << "Radius:   " << radius << " m" << endl;
    cout << "chi2/ndf: " << chi2Circle << " / " << (n - 3) << endl;

    // ----------------------------------------------
    // Kalman filtering of the measured hits
    // ----------------------------------------------

    KFResult kf = kalmanFilter(x, y, kSigma, kQ);
    if (!kf.ok) return;

    cout << "\nKalman filter (hits after the 3-hit seed)" << endl;
    cout << setw(4) << "hit" << setw(12) << "y_meas" << setw(12) << "y_pred"
         << setw(12) << "innov" << setw(12) << "sqrt(S)" << setw(10) << "pull"
         << setw(12) << "y_filt" << endl;
    for (int i = 3; i < n; i++) {
        cout << setw(4) << i << setw(12) << y[i] << setw(12) << kf.predY[i]
             << setw(12) << kf.innov[i] << setw(12) << sqrt(kf.S[i])
             << setw(10) << kf.pull[i] << setw(12) << kf.filtY[i] << endl;
    }
    cout << "Filter chi2/ndf: " << kf.chi2 << " / " << kf.ndf << endl;

    // ----------------------------------------------
    // Plot 1: measured hits and fitted circle
    // ----------------------------------------------

    TGraphErrors* hits = new TGraphErrors(n);
    for (int i = 0; i < n; i++) {
        hits->SetPoint(i, x[i], y[i]);
        hits->SetPointError(i, 0.0, kSigma);   // error bars on y only
    }

    const double xLo = x.front() - 0.25;
    const double xHi = x.back()  + 0.20;
    const int nArc = 300;

    TGraph* circle = new TGraph();
    for (int i = 0; i < nArc; i++) {
        double xa = xLo + (xHi - xLo) * i / (nArc - 1.0);
        double ya;
        if (circleY(xa, xc, yc, radius, branch, ya)) circle->SetPoint(circle->GetN(), xa, ya);
    }

    TCanvas* c1 = new TCanvas("c1", "Track reconstruction", 800, 700);

    hits->SetTitle("Particle track reconstruction;x (m);y (m)");
    hits->SetMarkerStyle(20);
    hits->SetMarkerColor(kBlue);
    hits->SetMarkerSize(1.2);

    circle->SetLineColor(kRed);
    circle->SetLineWidth(2);

    hits->Draw("AP");
    circle->Draw("L SAME");

    TLegend* leg1 = new TLegend(0.60, 0.75, 0.88, 0.88);
    leg1->AddEntry(hits, "Measured hits", "p");
    leg1->AddEntry(circle, Form("Circle fit (#chi^{2}/ndf = %.1f/%d)", chi2Circle, n - 3), "l");
    leg1->Draw();

    c1->SaveAs("circle_reconstruction.png");

    // ----------------------------------------------
    // Plot 2: Kalman prediction and filtered track
    // ----------------------------------------------

    TGraph* gPred = new TGraph();
    TGraph* gFilt = new TGraph();

    for (int i = 0; i < n; i++) {
        gPred->SetPoint(i, x[i], kf.predY[i]);
        gFilt->SetPoint(i, x[i], kf.filtY[i]);
    }

    gPred->SetLineColor(kGreen + 2);
    gPred->SetLineWidth(2);
    gPred->SetMarkerStyle(21);
    gPred->SetMarkerColor(kGreen + 2);

    gFilt->SetLineColor(kOrange + 7);
    gFilt->SetLineWidth(2);
    gFilt->SetLineStyle(2);
    gFilt->SetMarkerStyle(22);
    gFilt->SetMarkerColor(kOrange + 7);

    TCanvas* c2 = new TCanvas("c2", "Kalman filter", 800, 700);

    hits->Draw("AP");
    gPred->Draw("LP SAME");
    gFilt->Draw("LP SAME");

    TLegend* leg2 = new TLegend(0.50, 0.72, 0.88, 0.88);
    leg2->AddEntry(hits,  "Measured hits", "p");
    leg2->AddEntry(gPred, "Kalman prediction (before update)", "lp");
    leg2->AddEntry(gFilt, "Kalman filtered (after update)", "lp");
    leg2->Draw();

    c2->SaveAs("kalman_reconstruction.png");

    // ----------------------------------------------
    // Plot 3: innovations on the real data
    // ----------------------------------------------

    TH1D* hResidual = new TH1D("hResidual",
        "Kalman innovation; y residual (m); Counts", 20, -0.05, 0.05);
    TH1D* hPull = new TH1D("hPull",
        "Kalman pull; innovation / #sqrt{S}; Counts", 20, -3, 3);

    for (int i = 3; i < n; i++) {
        hResidual->Fill(kf.innov[i]);
        hPull->Fill(kf.pull[i]);
    }

    TCanvas* c3 = new TCanvas("c3", "Residuals", 800, 600);
    hResidual->Draw();
    c3->SaveAs("kalman_residuals.png");

    cout << "\nMean Kalman innovation: " << hResidual->GetMean() << " m" << endl;

    // ----------------------------------------------
    // Plot 4: toy MC pull check
    // Generate many tracks on the fitted circle, smear with kSigma,
    // run the same filter and histogram the pulls.
    // For a consistent filter the pulls are N(0,1).
    // ----------------------------------------------

    TRandom3 rng(12345);
    const int nToys = 5000;

    TH1D* hPullToy = new TH1D("hPullToy",
        "Toy MC Kalman pulls; innovation / #sqrt{S}; Counts", 60, -5, 5);

    vector<double> yTrue(n);
    bool truthOk = true;
    for (int i = 0; i < n; i++) {
        if (!circleY(x[i], xc, yc, radius, branch, yTrue[i])) truthOk = false;
    }

    if (truthOk) {
        for (int t = 0; t < nToys; t++) {
            vector<double> ySmeared(n);
            for (int i = 0; i < n; i++) ySmeared[i] = yTrue[i] + rng.Gaus(0.0, kSigma);

            KFResult toy = kalmanFilter(x, ySmeared, kSigma, kQ);
            if (!toy.ok) continue;

            for (int i = 3; i < n; i++) hPullToy->Fill(toy.pull[i]);
        }

        TCanvas* c4 = new TCanvas("c4", "Toy pulls", 800, 600);
        gStyle->SetOptFit(1111);
        hPullToy->Fit("gaus", "Q");
        hPullToy->Draw();
        c4->SaveAs("kalman_pulls_toy.png");

        TF1* g = hPullToy->GetFunction("gaus");
        if (g) {
            cout << "\nToy MC pull fit: mean = " << g->GetParameter(1)
                 << ", sigma = " << g->GetParameter(2)
                 << "  (expect 0 and 1)" << endl;
        }
    } else {
        cerr << "Toy MC skipped: some hits lie outside the fitted circle." << endl;
    }

    cout << "Saved ROOT plots successfully." << endl;
}