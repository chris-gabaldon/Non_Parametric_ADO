
import numpy as np
np.int = int # to avoid adopy and numpy incompatibilities with the last numpy versions
np.float = float
np.object = object
np.str = str
np.bool = bool
from adopy import Task
from adopy import Model
from adopy import Engine
from ADO_Experiment import *

import random
import matplotlib.pyplot as plt
import matplotlib
from scipy.stats import bernoulli
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import time


# %% #### setting Engine class for adopy

task = Task(name='Example Experiment',  # Name of the task (optional)
            designs = ['x1'],    # Labels of design variables
            responses = ['choice'])    # Labels of response variables

def calculate_polinomial(x1,a,b,c, choice):
    """A function to compute the probability of a positive response."""   
    p = a*x1*x1 + b*x1 + c
    p[p>1]=1
    p[p<0]=0
    return bernoulli.logpmf(choice, p)

def calculate_exponential(x1,a,b,choice):
        """A function to compute the probability of a positive response."""   
        p = 1 -  a* np.exp(-b*x1)
        return bernoulli.logpmf(choice, p)
    
def calculate_logistic(x1, a, b, choice):
    p = 1/(1 + np.exp(-a*(x1-b)))
    return bernoulli.logpmf(choice, p)

def calculate_quadratic(x1, a, b, choice):
    p = a + b * (2*x1/9)**2   # 9=expan    
    p = np.clip(p, 0, 1)
    return bernoulli.logpmf(choice, p)

def calculate_powerlaw(x1, a, b, choice):
    p = 1 - a * (x1 + 1)**(-b)
    p = np.clip(p, 0, 1)
    return bernoulli.logpmf(choice, p)


## select the desired parametric model by uncommenting the lines

# model = Model( name='Logistic Model',
#               params=['a', 'b'],
#               task=task,
#               func=calculate_logistic)

# model = Model(name='Polinomial Model',   # Name of the model (optional)
#               params=['a', 'b','c'],  # Labels of model parameters
#               task = task,
#               func=calculate_polinomial)      # A log likelihood function

model = Model(name='Exponential Model',   # Name of the model (optional)
              params=['a', 'b'],  # Labels of model parameters
              task = task,
              func=calculate_exponential)      # A log likelihood function

# model = Model( name='Quadratic Model',
#               params=['a', 'b'],
#               task=task,
#               func=calculate_quadratic)

# model = Model(name='Power Law Model',
#               params=['a', 'b'],
#               task=task,
#               func=calculate_powerlaw)



# exponential grid (comment for another models)
grid_designs = {
    'x1': [0, 1, 2, 3, 4,5,6,7,8,9]}    # 100 grid points within [0, 50]

grid_param = {
    'a': np.linspace(0, 1, 25),  # 25 grid points within [-5, 5]
    'b': np.linspace(0, 5, 25),}  # 25 grid points within [-5, 5]

# ## logistic grid
# grid_param = {
#     'a': np.linspace(1.5, 5,30),
#     'b': np.linspace(3, 6, 30),}

# grid_designs = {
#     'x1': [0, 1, 2, 3, 4,5,6,7,8,9]}


# #quadratic grid
# grid_param = {
#     'a': np.linspace(0, 1, 50),
#     'b': np.linspace(0, 1, 50),
# }


# #pow law grid
# grid_param = {
#     'a': np.linspace(0, 1, 40),
#     'b': np.linspace(0, 4, 40),
# }


grid_designs = {
    'x1': [0, 1, 2, 3, 4,5,6,7,8,9]}

grid_response = {
    'choice': [0, 1]  # Binary choice
}

# %% 

def test_design_selection_methods(trials,n,k,true):   
    #### defining variables for the simulation of different design selection algorithm
    
    # coherences = list(range(n)) # this is stimulus strenght
      
    questions_per_coherence = np.zeros(n)
    # questions_per_coherence[0] = 1   # decomment when using a logis model    
    answers_per_coherence = np.zeros(n)
    
    questions_per_coherence_random = np.zeros(n)
    # questions_per_coherence_random[0] = 1   # decomment when using a logis model
    answers_per_coherence_random = np.zeros(n)
    
    questions_per_coherence_paraADO = np.zeros(n)
    # questions_per_coherence_paraADO[0] = 1   # decomment when using a logis model
    answers_per_coherence_paraADO = np.zeros(n)
    
    #results of the trials at each design to be used during the simulations    
    results = np.zeros(shape=(trials,n))
    for i in range(len(true)):
        for j  in range(trials):
            results[j,i] = int(random.random()< true[i])
            
    
    ##### SIMULATIONS ######
    
    # non parametric ADO
    err_fre_ADO_perTrial = np.zeros(trials)
    err_Bayes_ADO_mean_perTrial = np.zeros(trials)
    err_Bayes_ADO_ML_perTrial = np.zeros(trials)
    
    exp_ADO = Experiment()
    exp_ADO .generate(n,k)
    for i in range(trials):
        if i<20:                            # We start the NADO simulation with 2 measurements in each design.
            fixed_list=list(range(10))*2
            design_number=fixed_list[i]
        else:
            design_number = exp_ADO.ADOchoose()
        answer = results[int(questions_per_coherence[design_number])][design_number]
        exp_ADO.update(design_number,answer)

        # for fre calculations
        questions_per_coherence[int(design_number)] += 1
        answers_per_coherence [int(design_number)] += answer
        
        ## errors calcularions
        # fre
        xs = answers_per_coherence.copy()
        ys = questions_per_coherence.copy()
        # print(ys)
        xs[questions_per_coherence == 0] = 1
        ys[questions_per_coherence == 0] = 1
        
        estimated_fre_ADO = xs/ys
        err_fre_ADO = estimated_fre_ADO - true
        err_fre_ADO_perTrial[i] = np.mean(err_fre_ADO*err_fre_ADO)
            

        
        ### ADITIONAL (decomment if necessary)
        
                
        # Bayes
        # Bayes ADO mean
        estimated_ADO_bayes_mean = exp_ADO.values*exp_ADO.p
        estimated_ADO_bayes_mean   = estimated_ADO_bayes_mean.sum(axis = 1)
        
        err_ADO_bayes_mean = estimated_ADO_bayes_mean - true
        err_Bayes_ADO_mean_perTrial[i] = np.mean(err_ADO_bayes_mean*err_ADO_bayes_mean)

        
        # # Bayes ADO maximum likelihood
        # estimated_ADO_bayes_ML = exp_ADO.values[np.argmax(exp_ADO.p,axis=1)]
 
        # err_ADO_bayes_ML = estimated_ADO_bayes_ML - true
        # err_Bayes_ADO_ML_perTrial[i] = np.mean(err_ADO_bayes_ML*err_ADO_bayes_ML)
               
    # Random Bayesian
    err_fre_Random_perTrial = np.zeros(trials)
    err_Random_bayes_ML_perTrial =  np.zeros(trials)
    err_Random_bayes_mean_perTrial =  np.zeros(trials)

    exp_random = Experiment()
    exp_random.generate(n,k)
    for i in range(trials):    
        design_number = random.randint(0,n-1)
        answer = results[int(questions_per_coherence_random[design_number])][design_number]
        exp_random.update(design_number,answer)
        
      
        # for free calculations
        questions_per_coherence_random[int(design_number)] += 1
        answers_per_coherence_random[int(design_number)] += answer
        
        #error calculation
        xs = answers_per_coherence_random.copy()
        ys = questions_per_coherence_random.copy()
        xs[questions_per_coherence_random == 0] = 1
        ys[questions_per_coherence_random == 0] = 1
        
        estimated_fre_Random = xs/ys
        err_fre_Random = estimated_fre_Random - true
        err_fre_Random_perTrial[i] = np.mean(err_fre_Random*err_fre_Random)
        
        ## ADITIONAL (decomment if necessary)
        # # Bayes Random maximum likelihood
        estimated_Random_bayes_ML = exp_random.values[np.argmax(exp_random.p,axis=1)]
 
        err_Random_bayes_ML = estimated_Random_bayes_ML - true
        err_Random_bayes_ML_perTrial[i] = np.mean(err_Random_bayes_ML*err_Random_bayes_ML)
        
        # Bayes Random mean
        estimated_Random_bayes_mean = exp_random.values*exp_random.p
        estimated_Random_bayes_mean = estimated_Random_bayes_mean.sum(axis = 1)
        
        err_Random_bayes_mean = estimated_Random_bayes_mean - true
        err_Random_bayes_mean_perTrial[i] = np.mean(err_Random_bayes_mean*err_Random_bayes_mean)

    # parametric ADO
    err_paraADO_perTrial = np.zeros(trials)

    engine = Engine(model=model,                  # Model object
                    task=task,                    # Task object
                    grid_design=grid_designs,      # grid for design variables
                    grid_param=grid_param,        # grid for model parameters
                    grid_response=grid_response)  # grid for response variables
    
    for i in range(trials):
        design = engine.get_design()
        design_number = int(design['x1'])
        answer = results[int(questions_per_coherence_paraADO[design_number])][design_number]
        engine.update(design, answer)
        
        # for free calculations
        questions_per_coherence_paraADO[int(design_number)] += 1
        answers_per_coherence_paraADO[int(design_number)] += answer
        
        # parametric error calculation
        #expo
        estimated_paraADO = 1 -  engine.post_mean['a']* \
        np.exp(-engine.post_mean['b']*np.array(range(10)))
        estimated_paraADO[estimated_paraADO>1]=1
        
        # print(engine.post_mean['a'],engine.post_mean['b'])
        
        #logistic
        # estimated_paraADO =  1/( 1 + np.exp(-engine.post_mean['a'] * (np.array([0, 1, 2, 3,4,5,6,7,8,9])-engine.post_mean['b'])))
        # estimated_paraADO[estimated_paraADO>1]=1

        #quadratic
        # estimated_paraADO = ( engine.post_mean['a']+ engine.post_mean['b'] * (2*np.array([0, 1, 2, 3,4,5,6,7,8,9])/9)**2)
        # estimated_paraADO = np.clip(estimated_paraADO, 0, 1)
        
        #pow
        # estimated_paraADO = ( 1- engine.post_mean['a']* (np.array([0, 1, 2, 3,4,5,6,7,8,9]) + 1)**(-engine.post_mean['b']))

        # estimated_paraADO = np.clip(estimated_paraADO, 0, 1)
        
        
        
        err_paraADO = estimated_paraADO - true
        err_paraADO_perTrial[i] = np.mean(err_paraADO*err_paraADO)
        
       
        
        
    
    # print('\nquestions_per_coherence non parametric ADO',questions_per_coherence)
    # print('\nquestions_per_coherence Random',questions_per_coherence_random)
    # print('\nquestions_per_coherence parametric ADO',questions_per_coherence_paraADO)
    
    ########## ESTIMATIONS AT THE END OF THE RUN ##########
    
    # parametric ADO model
    
    # estimated_paraADO = engine.post_mean['a']*np.array([0, 1, 2, 3,4])**2 \
    #     + engine.post_mean['b']*np.array([0, 1, 2, 3,4]) \
    #     + engine.post_mean['c']
        
   #expo 
    estimated_paraADO = 1 -  engine.post_mean['a']* \
    np.exp(-engine.post_mean['b']*np.array([0, 1, 2, 3,4,5,6,7,8,9]))
    estimated_paraADO[estimated_paraADO>1]=1
    
    #logis
    # estimated_paraADO =  1/( 1 + np.exp(-engine.post_mean['a'] * (np.array([0, 1, 2, 3,4,5,6,7,8,9])-engine.post_mean['b'])))
    # estimated_paraADO[estimated_paraADO>1]=1
    
    #quadra
    # estimated_paraADO = ( engine.post_mean['a']+ engine.post_mean['b'] * (2*np.array([0, 1, 2, 3,4,5,6,7,8,9])/9)**2)
    # estimated_paraADO = np.clip(estimated_paraADO, 0, 1)
    
    # #pow
    # estimated_paraADO = ( 1- engine.post_mean['a']* (np.array([0, 1, 2, 3,4,5,6,7,8,9]) + 1)**(-engine.post_mean['b']))

    # estimated_paraADO = np.clip(estimated_paraADO, 0, 1)

    # print('mean a:',engine.post_mean['a'])
    # print('mean b:',engine.post_mean['b'])
    # print('mean c:',engine.post_mean['c'])
    
    # # Bayes ADO mean
    # estimated_ADO_bayes_mean = exp_ADO.values*exp_ADO.p
    # estimated_ADO_bayes_mean   = estimated_ADO_bayes_mean.sum(axis = 1)
    
    # # Bayes ADO maximum likelihood
    # estimated_ADO_bayes_ML = exp_ADO.values[np.argmax(exp_ADO.p,axis=1)]
    
    # ADO free
    answers_per_coherence[questions_per_coherence == 0] = 1
    questions_per_coherence[questions_per_coherence == 0] = 1
    estimated_fre_ADO = answers_per_coherence/questions_per_coherence
    
    # ADO Random fre
    estimated_fre_Random = answers_per_coherence_random/questions_per_coherence_random

    # parametric ADO
    answers_per_coherence_paraADO[questions_per_coherence_paraADO == 0] = 1
    questions_per_coherence_paraADO[questions_per_coherence_paraADO == 0] = 1
    estimated_fre_paraADO = answers_per_coherence_paraADO/questions_per_coherence_paraADO
       
    
    return err_fre_ADO_perTrial, err_fre_Random_perTrial, err_paraADO_perTrial,\
        err_Bayes_ADO_mean_perTrial, err_Bayes_ADO_ML_perTrial, err_Random_bayes_ML_perTrial,\
        err_Random_bayes_mean_perTrial
    
########## SIMULATIONS ###################
# hiperparameters
trials = 300
k = 100
n = 10
designs = np.array(range(n))

####### ground truth

# true = [0.005,0.5,0.6,0.995,0.995]

# true = [0.0,0.5,0.6,1,1]
# 
# # polinomial true
# true = 0.2*(0.5*np.array([0, 1, 2, 3,4])**2 + 0.125*designs + 0.05)
# true[true>1] = 1

# exponential true
# true = 1 -   np.exp(-1.5*designs) # --> exponenteial model
# true[true>1] = 1
# true= [0.2,0.6,1,1,1,1,1,1,1,1] # pseudo expo ---> slighty deviated model
true= [0.1,0.3,0.7,0.9,1,1,1,1,1,1] # ---> extreme deviated model
# true[true>1] = 1
# plt.plot(true)
# plt.plot(true_2,'s')

# power law true
# true = 1 - 0.9 * (designs + 1)**(-2.5)
# true= [0.1,0.4,0.6,0.8,0.9,1,1,1,1,1] #pseudo pow
# true= [0.1,0.3,0.5,0.7,0.8,0.9,0.95,1,1,1] #pseudo pow extreme


#quadratic
# true = 0.05 + 0.1 * (2*designs/9)**2
# true = np.clip(true, 0, 1)

# logistic
# true =1/(1 + np.exp(-2*(designs-4.5)))

# true= np.array([0,0,0.0,0,0.4,0.6,1,1,1,1]) #pseudo logis
# true= np.array([0,0,0.1,0.2,0.4,0.6,0.8,0.9,1,1]) #pseudo logis extreme

# true = [0.2,0.6,0.9,0.95,1,1,1,1,1]
# plt.plot(true,'.')
# plt.plot(true_2,'s')

# true = [0.2,0.65,0.98,1,1]

plt.figure(1)
plt.scatter(list(range(len(true))), true)


#### CALL Function
realizations = 15
mean_errors_free_ADO = np.zeros(trials)
mean_errors_free_Random = np.zeros(trials)
mean_errors_paraADO = np.zeros(trials)
mean_errors_BayesADO_mean = np.zeros(trials)
mean_errors_BayesADO_ML = np.zeros(trials)
mean_errors_BayesRandom_ML = np.zeros(trials)
mean_errors_BayesRandom_mean = np.zeros(trials)

start_time = time.time()

for i in range(realizations):
    print("\rrun number:",i+1, end='', flush=True)
    out = test_design_selection_methods(trials,n,k,true)
    
    mean_errors_free_ADO = mean_errors_free_ADO + out[0]/realizations
    mean_errors_free_Random = mean_errors_free_Random + out[1]/realizations
    mean_errors_paraADO = mean_errors_paraADO + out[2]/realizations
    mean_errors_BayesADO_mean = mean_errors_BayesADO_mean + out[3]/realizations
    mean_errors_BayesADO_ML = mean_errors_BayesADO_ML + out[4]/realizations
    mean_errors_BayesRandom_ML = mean_errors_BayesRandom_ML + out[5]/realizations
    mean_errors_BayesRandom_mean = mean_errors_BayesRandom_mean + out[6]/realizations

# ######
       
# # print("\n")

end_time = time.time()
# Calculate the duration
duration = end_time - start_time
print(f"\nThe block of code took {duration} seconds to execute.")

###############
#%% visualization 
fig = plt.figure(5, figsize=(8,6))
ax = fig.add_subplot(111)
# ax.plot(list(range(trials)),np.log10(mean_errors_free_ADO), c='k')
# ax.scatter(list(range(trials)),np.log10(mean_errors_free_ADO), c='k',marker='o', label='NADO fre')
# ax.plot(list(range(trials)),np.log10(mean_errors_free_Random), c='orange')
# ax.scatter(list(range(trials)),np.log10(mean_errors_free_Random), c='orange',marker='s', label='Random fre')
ax.plot(list(range(trials)),np.log10(mean_errors_paraADO), c='pink')
ax.scatter(list(range(trials)),np.log10(mean_errors_paraADO), c='pink',marker='^', label='paraADO')
ax.plot(list(range(trials)),np.log10(mean_errors_BayesADO_mean), c='b')
ax.scatter(list(range(trials)),np.log10(mean_errors_BayesADO_mean), c='b', label='NADO')
# ax.plot(list(range(trials)),np.log10(mean_errors_BayesADO_ML), c='yellow')
# ax.scatter(list(range(trials)),np.log10(mean_errors_BayesADO_ML), c='yellow', label='BayesADO_ML')
# ax.plot(list(range(trials)),np.log10(mean_errors_BayesRandom_ML), c='r')
# ax.scatter(list(range(trials)),np.log10(mean_errors_BayesRandom_ML), c='r',marker='s', label='BayesRandom_ML')
ax.plot(list(range(trials)),np.log10(mean_errors_BayesRandom_mean), c='r')
ax.scatter(list(range(trials)),np.log10(mean_errors_BayesRandom_mean), c='r', label='Random')

ax.set_xlabel('Trial',fontsize=16)
ax.set_ylabel('log(MSE)', fontsize=16)
ax.legend(loc='lower left',fontsize=14)
ax.tick_params(axis='both', labelsize=14)
ax_inset = fig.add_axes([0.62, 0.58, 0.25, 0.25])

# inset plot
x_inset = designs
y_inset = true
auxx=np.linspace(0,9,100)
# ax_inset.scatter(x_inset, 1-np.array(y_inset),label='ground truth') #logis
# ax_inset.plot(auxx, 1- 1/(1+np.exp(-3*(auxx-4.5))),linewidth=2,linestyle='--',color='k',label='Logis model')

ax_inset.scatter(x_inset, 1-np.array(y_inset),label='ground truth') #expo
ax_inset.plot(auxx,np.exp(-1.5*auxx),linewidth=2,linestyle='--',color='k',label='Exp. model')

# ax_inset.scatter(x_inset, 1-np.array(y_inset),label='ground truth') #quadra
# ax_inset.plot(auxx,1-(0.05 + 0.2 * (2*auxx/9)**2),linewidth=2,linestyle='--',color='k',label='Quadra. model')

# ax_inset.scatter(x_inset, 1-np.array(y_inset),label='ground truth') #quadra
# ax_inset.plot(auxx,1-(1 - 0.9 * (auxx + 1)**(-2.5)),linewidth=2,linestyle='--',color='k',label='param. model')

ax_inset.set_xlabel("design", fontsize=12)
ax_inset.set_ylabel("probability", fontsize=12)
ax_inset.tick_params(axis='both', labelsize=10)
ax_inset.set_xticks([0,2,4,6,8])
ax_inset.set_yticks([0,0.5,1])
ax_inset.legend(loc='upper right',fontsize=10)


plt.show()

# plt.scatter(list(range(trials)),mean_errors_free_Random/mean_errors_free_ADO, c='black', label='Random Fre')
# plt.plot(list(range(trials)),mean_errors_free_Random/mean_errors_free_ADO, c='pink')
