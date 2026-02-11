const rows = 5;
const cols = 5;

const stepReward = -0.1;
const goalReward = 10;
const pitReward = -10;

const theta = 0.001;        // convergence threshold for VI + eval
const evalSweepsPerStep = 20; // how many policy-eval sweeps per "Step" (tweak 10-50)

let gamma = 0.9;
let values, policy;
let iteration = 0;

// Grid layout (same as your screenshot)
const goal = [4, 4];
const pit = [4, 0];
const obstacle = [2, 2];

const actions = ["up", "down", "left", "right"];

const directions = {
  up: [-1, 0],
  down: [1, 0],
  left: [0, -1],
  right: [0, 1]
};

// ---------- Init ----------
function init() {
  values = Array.from({ length: rows }, () => Array(cols).fill(0));

  // initialize a random-ish policy (or fixed right arrows)
  policy = Array.from({ length: rows }, () => Array(cols).fill("right"));
  // Optional: random policy to show PI behavior better
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      if (!isTerminal(i, j)) policy[i][j] = actions[Math.floor(Math.random() * actions.length)];
    }
  }

  iteration = 0;

  document.getElementById("iteration").innerText = iteration;
  document.getElementById("delta").innerText = "0.00000";
  document.getElementById("status").innerText = "Running";

  drawGrid();
}

// ---------- Helpers ----------
function isTerminal(i, j) {
  return (
    (i === goal[0] && j === goal[1]) ||
    (i === pit[0] && j === pit[1]) ||
    (i === obstacle[0] && j === obstacle[1])
  );
}

function reward(i, j) {
  if (i === goal[0] && j === goal[1]) return goalReward;
  if (i === pit[0] && j === pit[1]) return pitReward;
  return stepReward;
}

function getNextState(i, j, action) {
  const [di, dj] = directions[action];
  const ni = i + di;
  const nj = j + dj;

  // wall bounce
  if (ni < 0 || nj < 0 || ni >= rows || nj >= cols) return [i, j];
  // obstacle bounce
  if (ni === obstacle[0] && nj === obstacle[1]) return [i, j];

  return [ni, nj];
}

// 80% intended, 10% left turn, 10% right turn
function getTransitions(i, j, action) {
  const leftTurn = { up: "left", down: "right", left: "down", right: "up" };
  const rightTurn = { up: "right", down: "left", left: "up", right: "down" };

  return [
    { action: action, prob: 0.8 },
    { action: leftTurn[action], prob: 0.1 },
    { action: rightTurn[action], prob: 0.1 }
  ];
}

function arrow(action) {
  return { up: "↑", down: "↓", left: "←", right: "→" }[action];
}

// Expected return for taking `action` at state (i,j)
function Q(i, j, action) {
  let expected = 0;

  for (const t of getTransitions(i, j, action)) {
    const [ni, nj] = getNextState(i, j, t.action);
    expected += t.prob * (reward(ni, nj) + gamma * values[ni][nj]);
  }

  return expected;
}

// ---------- Value Iteration ----------
function valueIterationStep() {
  let delta = 0;
  const newValues = JSON.parse(JSON.stringify(values));

  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      if (isTerminal(i, j)) continue;

      let bestValue = -Infinity;
      let bestAction = "right";

      for (const a of actions) {
        const q = Q(i, j, a);
        if (q > bestValue) {
          bestValue = q;
          bestAction = a;
        }
      }

      newValues[i][j] = bestValue;
      policy[i][j] = bestAction; // keep greedy policy for display
      delta = Math.max(delta, Math.abs(bestValue - values[i][j]));
    }
  }

  values = newValues;
  return delta;
}

// ---------- Policy Iteration ----------
// Policy Evaluation: evaluate V^pi with iterative sweeps
function policyEvaluationSweeps(numSweeps) {
  let delta = 0;

  for (let sweep = 0; sweep < numSweeps; sweep++) {
    delta = 0;
    const newValues = JSON.parse(JSON.stringify(values));

    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        if (isTerminal(i, j)) continue;

        const a = policy[i][j];
        const v = Q(i, j, a);

        newValues[i][j] = v;
        delta = Math.max(delta, Math.abs(v - values[i][j]));
      }
    }

    values = newValues;

    // early exit if evaluation already converged
    if (delta < theta) break;
  }

  return delta;
}

// Policy Improvement: greedy w.r.t current V
function policyImprovement() {
  let stable = true;

  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      if (isTerminal(i, j)) continue;

      const oldAction = policy[i][j];

      let bestAction = oldAction;
      let bestValue = -Infinity;

      for (const a of actions) {
        const q = Q(i, j, a);
        if (q > bestValue) {
          bestValue = q;
          bestAction = a;
        }
      }

      policy[i][j] = bestAction;
      if (bestAction !== oldAction) stable = false;
    }
  }

  return stable;
}

// One "Step" for Policy Iteration = (Eval for N sweeps) + (Improve once)
function policyIterationStep() {
  const evalDelta = policyEvaluationSweeps(evalSweepsPerStep);
  const stable = policyImprovement();
  return { evalDelta, stable };
}

// ---------- UI Drawing ----------
function drawGrid() {
  const grid = document.getElementById("grid");
  grid.style.gridTemplateColumns = `repeat(${cols}, 75px)`;
  grid.innerHTML = "";

  const flat = values.flat();
  const max = Math.max(...flat);
  const min = Math.min(...flat);

  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const cell = document.createElement("div");
      cell.className = "cell";

      if (i === goal[0] && j === goal[1]) {
        cell.style.background = "#28a745";
        cell.innerText = "Goal";
      } else if (i === pit[0] && j === pit[1]) {
        cell.style.background = "#dc3545";
        cell.innerText = "Pit";
      } else if (i === obstacle[0] && j === obstacle[1]) {
        cell.style.background = "#343a40";
      } else {
        const norm = (values[i][j] - min) / (max - min + 1e-9);
        cell.style.background = `rgba(0, 123, 255, ${norm})`;

        cell.innerHTML = values[i][j].toFixed(2);

        const pol = document.createElement("div");
        pol.className = "policy";
        pol.innerText = arrow(policy[i][j]);
        cell.appendChild(pol);
      }

      grid.appendChild(cell);
    }
  }

  document.getElementById("iteration").innerText = iteration;
}

// ---------- Events ----------
document.getElementById("gamma").oninput = function () {
  gamma = parseFloat(this.value);
  document.getElementById("gammaValue").innerText = gamma.toFixed(2);
};

document.getElementById("stepBtn").onclick = function () {
  const algo = document.getElementById("algorithm").value;

  let deltaToShow = 0;

  if (algo === "value") {
    const delta = valueIterationStep();
    deltaToShow = delta;
    if (delta < theta) document.getElementById("status").innerText = "Converged";
    else document.getElementById("status").innerText = "Running";
  } else {
    const { evalDelta, stable } = policyIterationStep();
    deltaToShow = evalDelta;
    if (stable && evalDelta < theta) document.getElementById("status").innerText = "Converged";
    else document.getElementById("status").innerText = "Running";
  }

  iteration++;
  document.getElementById("delta").innerText = deltaToShow.toFixed(5);
  drawGrid();
};

document.getElementById("resetBtn").onclick = function () {
  init();
};

// ---------- Start ----------
init();
