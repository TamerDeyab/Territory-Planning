# BOTDP_lazy model (Initial version: tested and working)
import gurobipy as gp
from gurobipy import GRB

def BOTDP_lazy(p, df, objectives=['inertia'], balancingCriteria='time', time_limit=None, MIPGap=None, instance=0):
    """
    Build and solve BOTDP using a lazy-constraint callback for connectivity (constraint (10)).
    - p: number of territories
    - df: dataframe with columns ['CFSAUID','xCoor','yCoor','demand','nCustomers'] (indexing by CFSAUID assumed)
    - objectives: list with one or two objective keys ('inertia' or 'dispersion' or 'maxDeviationInCustomers')
    - time_limit, MIPGap: optional Gurobi params
    Returns: solved model
    """

    # --- model and data preparation ---
    model = gp.Model("BOTDP_lazy")

    # V = iterable of node ids (CFSAUID)
    V = list(df['CFSAUID'].unique())
    # coordinate dicts
    x_coor = df.set_index('CFSAUID')['xCoor'].to_dict()
    y_coor = df.set_index('CFSAUID')['yCoor'].to_dict()
    demand_1 = df.set_index('CFSAUID')['demand'].to_dict()
    nCustomers_1 = df.set_index('CFSAUID')['nCustomers'].to_dict()

    demand = {k:v*probabilityOfVisits[k] for k,v in demand_1.items()}
    nCustomers = {k:v*probabilityOfVisits[k] for k,v in nCustomers_1.items()}
    speed = 90  # km/h
    time = { fsa:(distance[fsa]/speed)*probabilityOfVisits[fsa] for fsa in df['CFSAUID'].unique() }  # in hours

    # adjacency must be provided as dict: adjacency[j] -> list of neighbor ids
    # (you must define/provide this adjacency before calling the function)
    # e.g. adjacency = build_adjacency_from_polygons(gdf)
    try:
        adjacency = globals()['adjacency']   # attempt to pick adjacency from global scope
    except Exception:
        raise RuntimeError("Please define `adjacency` (dict: node -> list of neighbors) in the environment before calling.")

    # Parameters
    gamma = 0.5
    mu1 = sum(nCustomers.values()) / p
    if balancingCriteria=='volume':
        mu2 = sum(demand.values()) / p
    elif balancingCriteria=='time':
        mu2 = sum(time.values()) / p
    elif balancingCriteria=='nCustomers':
        mu2 = sum(nCustomers.values()) / p
    
    # --- Variables ---
    # x[j,i] = 1 if basic unit j assigned to center i
    x = model.addVars(V, V, vtype=GRB.BINARY, name='x')

    # deltas for deviation (linearization of absolute value)
    deltaPos = model.addVars(V, vtype=GRB.CONTINUOUS, name='deltaPos')
    deltaNeg = model.addVars(V, vtype=GRB.CONTINUOUS, name='deltaNeg')

    # max deviation variable (objective candidate)
    maxDev = model.addVar(vtype=GRB.CONTINUOUS, name='maxDeviationInCustomers')

    model.update()

    # --- Objective(s) ---
    # inertia (dispersion measure using squared distances) and dispersion (euclidean) examples:
    inertia_expr = gp.quicksum(((x_coor[i]-x_coor[j])**2 + (y_coor[i]-y_coor[j])**2) * x[j,i]
                               for i in V for j in V)
    dispersion_expr = gp.quicksum(((x_coor[i]-x_coor[j])**2 + (y_coor[i]-y_coor[j])**2)**0.5 * x[j,i]
                                  for i in V for j in V)

    formula = {
        'inertia': inertia_expr,
        'dispersion': dispersion_expr,
        'maxDeviationInCustomers': maxDev
    }

    if len(objectives) == 1:
        model.setObjective(formula[objectives[0]], GRB.MINIMIZE)
    else:
        # Set lexicographic objectives using setObjectiveN
        # first objective (index 0) high priority
        model.setObjectiveN(formula[objectives[0]], index=0, priority=1)
        model.setObjectiveN(formula[objectives[1]], index=1, priority=0)
        model.modelSense = GRB.MINIMIZE

    # --- Constraints (except connectivity constraint (10)) ---

    # (3) max customers deviation: deltaPos + deltaNeg <= maxDev   (for each territory i)
    model.addConstrs((deltaPos[i] + deltaNeg[i] <= maxDev for i in V), name='customersDeviation')

    # (4) nonlinear removed (redundant) -- DO NOT add deltaPos[i]*deltaNeg[i] == 0

    # (5) relative deviation: deltaPos - deltaNeg == (sum nCustomers[j]*x[j,i] - mu1 * x[i,i]) / mu1
    for i in V:
        model.addConstr(deltaPos[i] - deltaNeg[i] ==
                        (gp.quicksum(nCustomers[j] * x[j,i] for j in V) - mu1 * x[i,i]) / (mu1 if mu1 != 0 else 1e-9),
                        name=f"relativeDeviation_{i}")

    # (6) number of territories
    model.addConstr(gp.quicksum(x[i,i] for i in V) == p, name='NumberOfTerritories')

    # (7) unique assignment: sum_i x[j,i] == 1 for all j
    model.addConstrs((gp.quicksum(x[j,i] for i in V) == 1 for j in V), name='UniqueTerritoryAssignment')

    # (8) & (9) balancing constraints
    if balancingCriteria=='volume':
        model.addConstrs((gp.quicksum(demand[j] * x[j,i] for j in V) >= (1 - gamma) * mu2 * x[i,i]
                        for i in V), name='volumeLB')
        model.addConstrs((gp.quicksum(demand[j] * x[j,i] for j in V) <= (1 + gamma) * mu2 * x[i,i]
                        for i in V), name='volumeUB')
    elif balancingCriteria=='time':
        model.addConstrs((gp.quicksum(time[j] * x[j,i] for j in V) >= (1 - gamma) * mu2 * x[i,i]
                        for i in V), name='volumeLB')
        model.addConstrs((gp.quicksum(time[j] * x[j,i] for j in V) <= (1 + gamma) * mu2 * x[i,i]
                        for i in V), name='volumeUB')

    model.update()

    # --- Setup lazy constraints ---
    model.Params.LazyConstraints = 1
    if time_limit is not None:
        model.Params.TimeLimit = time_limit
    if MIPGap is not None:
        model.Params.MIPGap = MIPGap

    # Attach useful objects to model for callback access
    model._V = V
    model._adj = adjacency
    model._x = x

    # Helper: connected components among a set of nodes (using adjacency)
    def _connected_components(nodes, adj):
        nodeset = set(nodes)
        visited = set()
        comps = []
        for s in nodes:
            if s in visited:
                continue
            stack = [s]
            comp = []
            while stack:
                u = stack.pop()
                if u in visited:
                    continue
                visited.add(u)
                comp.append(u)
                for v in adj.get(u, []):
                    if v in nodeset and v not in visited:
                        stack.append(v)
            comps.append(comp)
        return comps

    # Callback that separates connectivity constraints (10)
    def _connectivity_callback(model_cb, where):
        if where == GRB.Callback.MIPSOL:
            # get objective value of this incumbent/candidate
            try:
                obj_val = model_cb.cbGet(GRB.Callback.MIPSOL_OBJ)
            except Exception:
                obj_val = None

            # read candidate assignment (x[j,i]) into a compact mapping assign[j] = i
            assign = {}
            for j in model._V:
                # find i with x[j,i] > 0.5 (binary)
                assigned_i = None
                for i in model._V:
                    val = model_cb.cbGetSolution(model._x[j,i])
                    if val > 0.5:
                        assigned_i = i
                        break
                assign[j] = assigned_i

            # helper to get nodes assigned to a center i
            def assigned_nodes_for_center(center):
                return [j for j,ci in assign.items() if ci == center]

            # track whether we add any cuts for this candidate
            cuts_added = False
            violated_centers = []

            # For each candidate center i, check assigned nodes and connectivity
            for i in model._V:
                assigned = assigned_nodes_for_center(i)
                if not assigned:
                    continue

                comps = _connected_components(assigned, model._adj)

                # For any component S that does NOT contain the center i, add cut
                for S in comps:
                    Sset = set(S)
                    if i in Sset:
                        continue

                    # compute boundary: neighbors of S not in S
                    boundary = set()
                    for j in S:
                        for nb in model._adj.get(j, []):
                            if nb not in Sset:
                                boundary.add(nb)

                    lhs = gp.quicksum(model._x[j,i] for j in S)
                    if not boundary:
                        # isolated component with no neighbors -> force these assignments to 0
                        model_cb.cbLazy(lhs <= 0)
                        cuts_added = True
                    else:
                        rhs = gp.quicksum(model._x[k,i] for k in boundary)
                        # add cut: sum_{j in S} x_{j,i} <= sum_{k in boundary} x_{k,i} - 1
                        model_cb.cbLazy(lhs <= rhs)
                        cuts_added = True

                    # record that center i had a violated component
                    violated_centers.append(i)

            # record the candidate solution (always)
            model._solutions.append({
                'type': 'candidate',
                'obj': obj_val,
                'assign': assign,                    # full mapping; consider compressing for large instances
                'violated_centers': list(set(violated_centers)),
                'cuts_added': cuts_added
            })

            # If no cuts were added, this candidate is feasible w.r.t. lazy constraints.
            # Mark it as feasible (optional duplicate entry) so you have an explicit "after cuts" record.
            if not cuts_added:
                model._solutions.append({
                    'type': 'feasible',
                    'obj': obj_val,
                    'assign': assign,
                    'violated_centers': [],
                    'cuts_added': False
                })


    # initialize solution log (attached to model so callback can access it)
    # each entry will be a dict: {'type': 'candidate'|'feasible', 'obj': float, 'assign': {j:i,...},
    #                            'violated_centers': [i,...], 'cuts_added': bool}
    model._solutions = []

    # --- Optimize with callback ---
    model.optimize(_connectivity_callback)


    # optional: convert to pandas DataFrame and save
    import pandas as pd
    records = []
    for idx, rec in enumerate(model._solutions):
        # flatten assign mapping to a compact string or keep as dict
        assign_str = ";".join(f"{j}:{rec['assign'][j]}" for j in rec['assign'])
        records.append({
            'index': idx,
            'type': rec['type'],
            'obj': rec['obj'],
            'violated_centers': ",".join(map(str, rec['violated_centers'])),
            'cuts_added': rec['cuts_added'],
            'assign': assign_str
        })

    df_solutions = pd.DataFrame.from_records(records)
    # save to CSV (path of your choice)
    df_solutions.to_csv(f"solutionLog/botdp_solution_log_{instance}.txt", index=False)

    # also attach DataFrame to model for later inspection
    model._solutions_df = df_solutions
   
    return model