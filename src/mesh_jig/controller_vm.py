"""Bounded interpreter for a deliberately small controller language.

Never exec/eval/import model code. Values are bounded JSON data; calls dispatch
only to interpreted functions and named scalar math primitives. No host objects,
attributes, filesystem, network, reflection, exceptions or bytecode are exposed.
"""
import ast
import copy
import json
import math
import operator


class Refused(ValueError): pass
class Returned(Exception):
    def __init__(self,value): self.value=value


MATH={k:getattr(math,k) for k in ('sqrt','sin','cos','acos','asin','atan2','floor','ceil','exp')}
MATH.update(abs=abs,min=min,max=max,len=len)
OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,
     ast.Mod:operator.mod,ast.Pow:operator.pow}
CMP={ast.Eq:operator.eq,ast.NotEq:operator.ne,ast.Lt:operator.lt,ast.LtE:operator.le,
     ast.Gt:operator.gt,ast.GtE:operator.ge,ast.In:lambda a,b:a in b,ast.NotIn:lambda a,b:a not in b}
ALLOWED=(ast.Module,ast.FunctionDef,ast.arguments,ast.arg,ast.Return,ast.Assign,ast.AugAssign,
         ast.If,ast.For,ast.While,ast.Expr,ast.Pass,ast.Name,ast.Constant,ast.List,ast.Tuple,ast.Dict,
         ast.Subscript,ast.BinOp,ast.UnaryOp,ast.BoolOp,ast.Compare,ast.IfExp,ast.Call,
         ast.Load,ast.Store,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.Mod,ast.Pow,ast.USub,ast.UAdd,ast.Not,
         ast.And,ast.Or,ast.Eq,ast.NotEq,ast.Lt,ast.LtE,ast.Gt,ast.GtE,ast.In,ast.NotIn)


def data(value,depth=0,budget=None):
    if budget is None: budget=[8192]
    budget[0]-=1
    if budget[0]<0: raise Refused('total value-node budget exceeded')
    if depth>24: raise Refused('value nesting limit exceeded')
    if value is None or type(value) is bool: return value
    if type(value) in (int,float):
        if not math.isfinite(value) or abs(value)>1e12: raise Refused('number outside finite +/-1e12 range')
    elif type(value) is str:
        if len(value)>256: raise Refused('string limit exceeded')
    elif type(value) in (list,tuple,dict):
        if len(value)>1024: raise Refused('collection limit exceeded')
        if type(value) is dict:
            if any(type(k) is not str for k in value): raise Refused('dictionary keys must be strings')
            for k,v in value.items(): data(k,depth+1,budget); data(v,depth+1,budget)
        else:
            for v in value: data(v,depth+1,budget)
    else: raise Refused('only JSON data is allowed')
    return value


class Controller:
    def __init__(self,source,*,fuel=30000):
        if len(source)>65536: raise Refused('controller exceeds 64 KiB')
        if type(fuel) is not int or not 100<=fuel<=100000: raise Refused('fuel must be 100..100000')
        try: tree=ast.parse(source)
        except (SyntaxError,RecursionError) as e: raise Refused(f'syntax error: {e}') from e
        nodes=list(ast.walk(tree))
        if len(nodes)>5000: raise Refused('AST limit exceeded')
        for node in nodes:
            if not isinstance(node,ALLOWED): raise Refused(f'line {getattr(node,"lineno",0)}: {type(node).__name__} is not allowed')
            if isinstance(node,ast.Name) and node.id.startswith('_'): raise Refused('private names are not allowed')
            if isinstance(node,ast.Call) and (not isinstance(node.func,ast.Name) or node.keywords): raise Refused('only named positional calls allowed')
        self.functions={}
        for node in tree.body:
            if not isinstance(node,ast.FunctionDef): raise Refused('only function definitions at module level')
            if node.decorator_list or node.returns or node.args.defaults or node.args.kw_defaults or node.args.vararg or node.args.kwarg or node.args.kwonlyargs or node.args.posonlyargs:
                raise Refused('plain positional function definitions only')
            if node.name in self.functions or node.name in MATH or node.name in ('range','pi') or node.name.startswith('_'): raise Refused('invalid/repeated function name')
            if any(isinstance(x,ast.FunctionDef) for statement in node.body for x in ast.walk(statement)): raise Refused('nested functions forbidden')
            self.functions[node.name]=node
        if not {'init','step'}<=self.functions.keys(): raise Refused('define init(config) and step(state, observation)')
        if len(self.functions['init'].args.args)!=1 or len(self.functions['step'].args.args)!=2: raise Refused('wrong init/step signature')
        self.limit=fuel; self.used=0; self.depth=0

    def tick(self):
        self.used+=1
        if self.used>self.limit: raise Refused('operation budget exceeded')

    def call(self,name,*args):
        self.used=0; self.depth=0
        data(list(args))
        if len(json.dumps(args,allow_nan=False))>65536: raise Refused('input data budget exceeded')
        try: result=self.function(name,copy.deepcopy(list(args)))
        except Refused: raise
        except (ArithmeticError,TypeError,KeyError,IndexError,ValueError) as e: raise Refused(f'controller error: {type(e).__name__}: {e}') from e
        data(result)
        if len(json.dumps(result,allow_nan=False))>65536: raise Refused('output/state budget exceeded')
        return result

    def function(self,name,args):
        self.tick()
        if name=='range':
            if not 1<=len(args)<=3 or any(type(a) is not int for a in args): raise Refused('integer range required')
            r=range(*args)
            if len(r)>1024: raise Refused('range limit exceeded')
            return list(r)
        if name in MATH:
            result=MATH[name](*args); return data(result)
        if name not in self.functions: raise Refused(f'unknown function {name}')
        node=self.functions[name]
        if len(args)!=len(node.args.args): raise Refused('wrong argument count')
        self.depth+=1
        if self.depth>24: raise Refused('call depth exceeded')
        env=dict(zip([a.arg for a in node.args.args],args))
        try: self.block(node.body,env)
        except Returned as r: return r.value
        finally: self.depth-=1
        return None

    def put(self,node,value,env):
        self.tick(); data(value)
        if isinstance(node,ast.Name): env[node.id]=value
        elif isinstance(node,(ast.List,ast.Tuple)):
            if not isinstance(value,(list,tuple)) or len(node.elts)!=len(value): raise Refused('unpacking mismatch')
            for target,v in zip(node.elts,value): self.put(target,v,env)
        elif isinstance(node,ast.Subscript):
            obj=self.expression(node.value,env); key=self.expression(node.slice,env)
            if type(obj) is dict and type(key) is not str: raise Refused('string dictionary key required')
            if type(obj) is list and type(key) is not int: raise Refused('integer list index required')
            if type(obj) not in (dict,list): raise Refused('assignment needs list/dict')
            obj[key]=value; data(obj)
        else: raise Refused('unsupported assignment target')

    def binary(self,op,a,b):
        if type(a) not in (int,float) or type(b) not in (int,float): raise Refused('arithmetic requires numbers')
        if isinstance(op,ast.Pow) and abs(b)>16: raise Refused('power exponent limit exceeded')
        return data(OPS[type(op)](a,b))

    def expression(self,node,env):
        self.tick()
        if isinstance(node,ast.Constant): return data(node.value)
        if isinstance(node,ast.Name):
            if node.id=='pi': return math.pi
            if node.id not in env: raise Refused(f'unknown value {node.id}')
            return env[node.id]
        if isinstance(node,(ast.List,ast.Tuple)): return data([self.expression(x,env) for x in node.elts])
        if isinstance(node,ast.Dict): return data({self.expression(k,env):self.expression(v,env) for k,v in zip(node.keys,node.values)})
        if isinstance(node,ast.Subscript): return self.expression(node.value,env)[self.expression(node.slice,env)]
        if isinstance(node,ast.BinOp): return self.binary(node.op,self.expression(node.left,env),self.expression(node.right,env))
        if isinstance(node,ast.UnaryOp):
            v=self.expression(node.operand,env)
            if isinstance(node.op,ast.Not): return not v
            if type(v) not in (int,float): raise Refused('unary arithmetic needs a number')
            return data(-v if isinstance(node.op,ast.USub) else v)
        if isinstance(node,ast.BoolOp):
            for item in node.values:
                v=self.expression(item,env)
                if isinstance(node.op,ast.And) and not v or isinstance(node.op,ast.Or) and v: return v
            return v
        if isinstance(node,ast.Compare):
            a=self.expression(node.left,env)
            for op,item in zip(node.ops,node.comparators):
                b=self.expression(item,env)
                if not CMP[type(op)](a,b): return False
                a=b
            return True
        if isinstance(node,ast.IfExp): return self.expression(node.body if self.expression(node.test,env) else node.orelse,env)
        if isinstance(node,ast.Call): return self.function(node.func.id,[self.expression(x,env) for x in node.args])
        raise Refused('unsupported expression')

    def block(self,statements,env):
        for node in statements:
            self.tick()
            if isinstance(node,ast.Return): raise Returned(self.expression(node.value,env) if node.value else None)
            if isinstance(node,ast.Assign):
                value=self.expression(node.value,env)
                for target in node.targets: self.put(target,value,env)
            elif isinstance(node,ast.AugAssign): self.put(node.target,self.binary(node.op,self.expression(node.target,env),self.expression(node.value,env)),env)
            elif isinstance(node,ast.If): self.block(node.body if self.expression(node.test,env) else node.orelse,env)
            elif isinstance(node,ast.For):
                values=self.expression(node.iter,env)
                if type(values) not in (dict,list,tuple): raise Refused('loop requires bounded collection')
                for value in list(values): self.put(node.target,value,env); self.block(node.body,env)
                self.block(node.orelse,env)
            elif isinstance(node,ast.While):
                while self.expression(node.test,env): self.block(node.body,env)
                self.block(node.orelse,env)
            elif isinstance(node,ast.Expr): self.expression(node.value,env)
            elif not isinstance(node,ast.Pass): raise Refused('unsupported statement')
