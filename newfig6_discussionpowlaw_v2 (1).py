# -*- coding: utf-8 -*-
"""
Created on Sun Aug 30 11:36:05 2026

@author: C_Gab
"""


from ADO_Experiment import *
from priors import *

import random
import matplotlib.pyplot as plt

import numpy as np
import scipy.stats
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


def get_ground_truth(expan, n, k, curve_type):
    x = np.linspace(0, expan, n)

        
    if curve_type == "powerlaw":
        a = scipy.stats.beta(2, 1).ppf(0.5)#rvs() #median value
        b = scipy.stats.beta(1, 4).ppf(0.5)#rvs() #median value
        y = (k-1) - (k-1)*(a*(x+1)**(-b))

    return y



list_trials=[300]
prior_types=['powerlaw']
n = 10 # number of design points
k = 100 # number of likelihood 
expan=1000

true_saturated=np.array([0.5,0.95,0.99,0.99,0.99,0.99,0.99,0.99,0.99,0.99])
true_power_law_median=get_ground_truth(expan, n, k, prior_types[0])/k

for trials in list_trials:
    for prior_type in prior_types:
        print("Initializing experiment ",prior_type)
        print("")
        if prior_type=='logistic': # to be consistent with the prior constructed in priors.py
            expan=300
        else:
            expan = 1000
        exp = Experiment()
        exp.generate(n,k) # generate the bins priors considering all monotonic curves equally probable
        aux = np.linspace(0, expan, n) # design points

            
        if prior_type=='powerlaw':
            prior = Prior() 
            p = prior.set_prior_pow(expan,n,k)
            exp.set_prior(p) # set the bins priors as the one calculated above 

        p_prior = exp.p.copy() 
        mat_prior = exp.mat.copy()
        invmat_prior = exp.invmat.copy()
        ind = 320 # number of runs used to average the MSE vs. trial curve
        xs = np.zeros(shape=(trials+1, 2,ind)) # to store each trial number
        MSEs = np.zeros(shape=(trials+1,2,ind)) # to store the MSE vs trials values
        infoGained = np.zeros(shape=(trials+1,2,ind)) # to store the information gained vs trials values
        designs = []
        random_designs=[]
        results = []
        
        for jj in range(2): # to perform the simulations first choosing designs according to our method and then randomly
            if jj==0:
                print("simulating ADO experiment:")
                print("")
            else:
                print("simulating random design experiment:")
                print("")
            for ii in range(ind): 
                print("run number:",ii)
                
                exp.reset()
                exp.set_prior_mat(p_prior, mat_prior, invmat_prior)      

                #decomment for running the ground truth variations

                true=true_saturated
                #true=true_power_law_median
                x = [0]
     

                estimated = exp.values*exp.p
                estimated = estimated.sum(axis = 1) # estimated model at the begining
                # estimated=exp.values[np.argmax(exp.p,axis=1)]
                err = estimated - true
                aux_err = np.mean(err*err) # error at the begining
                MSE = [aux_err]
                info = [exp.infoProgress()]
                for i in range(trials):  
                    if jj == 0: 
                        aux1 = exp.ADOchoose()  # select the design using our ADO algorithm
                        designs.append(aux1)
                    else:
                        aux1 = exp.RANDchoose() # select a random design
                        random_designs.append(aux1)
                    aux2 = random.random() # choose a random number between 1 and 0
                    if aux2 <= true[aux1]: # select if the result is 0 or 1 according to the probability given by the ground truth
                        exp.update(aux1,1)
                    else:
                        exp.update(aux1,0)  
                    results.append(aux2 <= true[aux1])
                    x.append(i+1)
                    estimated = exp.values*exp.p
                    estimated = estimated.sum(axis = 1)
                    # estimated=exp.values[np.argmax(exp.p,axis=1)] # for prior logis activate this line to reproduce paper figure
                    err = estimated - true
                    aux_err = np.mean(err**2)
                    MSE.append(aux_err)
                    info.append(exp.infoProgress())
                #aux1 = exp.ADOchoose()  
                #designs.append(aux1)    
                MSEs[:,jj,ii] = MSE
                xs[:,jj,ii] = x
                infoGained[:,jj,ii] = info
         
        #### Visualization
        colors = ["blue", "red"]
        stratName = ["NADO","Random"]
        # plot MSE vs trial
        
        fig=plt.figure(2)
        ax = fig.add_subplot(111)
        for i in range(2):

            ax.errorbar(xs[:,i].mean(axis = 1), np.log10(MSEs[:,i].mean(axis = 1)), yerr=0.434* MSEs[:,i].std(axis = 1)/MSEs[:,i].mean(axis = 1)/np.sqrt(ind), label=stratName[i],c=colors[i])
            ax.set_xlabel('trial', fontsize=16)
            ax.set_ylabel('log(MSE)', fontsize=16)
            ax.tick_params(axis='both', labelsize=14)
            ax.legend(stratName, fontsize=14,loc='lower left')
            
        # --- inset ---
        
        ax_inset = fig.add_axes([0.58,0.58,0.29,0.27])
        ax_inset.plot(range(n),1-true,'o-',label='ground-truth') 
        
        ax_inset.set_xlabel("design", fontsize=12)
        ax_inset.set_ylabel("probability", fontsize=12)
        ax_inset.set_xticks([2,4,6,8])
        ax_inset.set_yticks([0.5,0.3])
        ax_inset.legend(loc='lower right',fontsize=10)
        plt.show()
            
        # plot information gain vs trial    
        plt.figure(20)
        for i in range(2):
      
            plt.errorbar(xs[:,i].mean(axis = 1), infoGained[:,i].mean(axis = 1), yerr=infoGained[:,i].std(axis = 1)/np.sqrt(ind), label=stratName[i],c=colors[i])
            plt.xlabel('trial', fontsize=16)
            plt.ylabel('information gained', fontsize=16)
            plt.tick_params(axis='both', labelsize=14)

            # plt.legend(stratName, fontsize=14)
        plt.show()


#histogrem

d_plotted = np.arange(n)

hist_nado = np.bincount(designs, minlength=n) / len(designs)
hist_random = np.bincount(random_designs, minlength=n) / len(random_designs)

width = 0.3
fig, ax = plt.subplots(figsize=(6,3))

ax.bar(d_plotted - width/2,hist_nado,width=width,label='NADO',color='b',alpha=0.7,edgecolor='black')

ax.bar( d_plotted + width/2, hist_random, width=width, label='Random', alpha=0.7, color='r', edgecolor='black')
ax.tick_params(axis='both', labelsize=14)
ax.set_xticks([0,2,4,6,8])
ax.set_xlabel('design',fontsize=16)
ax.set_ylabel('frequency',fontsize=16)
ax.legend(fontsize=10,ncols=2)

plt.show()
